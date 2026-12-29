import logging
import os

import numpy as np
import pandas as pd
import requests

from src.agents.drift_stats import ks, psi
from src.config import CFG, env
from src.store import hopsworks_io as hio
from src.training import registry

log = logging.getLogger(__name__)
D = CFG["drift"]
GROUPS = {
    "aqi": ["aqi", "pm2_5", "pm10"],
    "temperature": ["temperature"],
    "precip": ["precip", "humidity"],
    "humidity": ["humidity"],
    "uv": ["uv"],
    "wind_speed": ["wind_speed", "wind_dir_sin", "wind_dir_cos"],
}
OBS = {m: m for m in ("aqi", "temperature", "precip", "humidity", "uv", "wind_speed")}


def data_drift(live, ref):
    out = {}
    for metric, cols in GROUPS.items():
        found = {}
        for c in cols:
            if c in live and c in ref and live[c].notna().sum() > 24:
                a, b = ref[c].dropna().to_numpy(), live[c].dropna().to_numpy()
                found[c] = (psi(a, b), ks(a, b)[1])
        if found:
            worst = max(found, key=lambda c: found[c][0])
            out[metric] = {"psi": found[worst][0], "ks_p": found[worst][1], "feature": worst}
    return out


def model_drift(ledger, raw, val_rmse, now):
    """Compare matured forecasts with what actually happened, against the usual validation error."""
    out = {}
    if ledger.empty or raw.empty:
        return out
    led = ledger.copy()
    led["target_time"] = pd.to_datetime(led["target_time"], utc=True)
    rw = raw.copy()
    rw["timestamp"] = pd.to_datetime(rw["timestamp"], utc=True)
    rw = rw.drop_duplicates("timestamp").set_index("timestamp")
    cutoff = now - pd.Timedelta(hours=D["error_window_hours"])
    led = led[(led["target_time"] <= now) & (led["target_time"] > cutoff)]
    for metric, col in OBS.items():
        l = led[led["metric"] == metric]
        actual = rw[col].reindex(l["target_time"]).to_numpy(dtype=float)
        pred = l["forecast"].to_numpy(dtype=float)
        ok = ~np.isnan(actual)
        if ok.sum() < D["min_pairs"]:
            out[metric] = {"status": "insufficient_data", "pairs": int(ok.sum())}
            continue
        rmse = float(np.sqrt(np.mean((pred[ok] - actual[ok]) ** 2)))
        base = val_rmse.get(metric)
        out[metric] = {
            "status": "ok",
            "rmse": rmse,
            "pairs": int(ok.sum()),
            "ratio": rmse / base if base else float("nan"),
        }
    return out


def _gh(method, path, **kw):
    repo = os.environ.get("GITHUB_REPOSITORY") or CFG["github"]["repo"]
    headers = {"Authorization": "Bearer " + env("GH_DISPATCH_TOKEN"), "Accept": "application/vnd.github+json"}
    r = requests.request(method, f"https://api.github.com/repos/{repo}{path}", headers=headers, timeout=30, **kw)
    r.raise_for_status()
    return r


def act(events, state, now):
    """Alert the team and trigger training, at most once per cooldown period."""
    last = state.get("last_drift_train_time") or ""
    if last and now - pd.Timestamp(last) < pd.Timedelta(hours=D["cooldown_hours"]):
        return "logged_only_cooldown", last
    lines = [
        "- %s drift on %s: score %.3f (threshold %s) %s"
        % (e["drift_type"], e["metric"], e["score"], e["threshold"], e["detail"])
        for e in events
    ]
    body = "Drift detected at " + str(now) + chr(10) * 2 + chr(10).join(lines)
    try:
        _gh("POST", "/issues", json={"title": "Drift detected: " + str(now), "body": body, "labels": ["drift"]})
        _gh("POST", "/actions/workflows/train.yml/dispatches", json={"ref": "main", "inputs": {"reason": "drift"}})
        return "issue_and_training_triggered", now.isoformat()
    except Exception as e:
        log.warning("could not notify or trigger training: %s", e)
        return "notify_failed", last


def drift_node(state):
    now = pd.Timestamp.now(tz="UTC").floor("h")
    ref, val_rmse = registry.load_reference()
    feats = hio.read(CFG["store"]["features"])
    feats["timestamp"] = pd.to_datetime(feats["timestamp"], utc=True)
    live = feats.sort_values("timestamp").tail(D["window_hours"])
    dd = data_drift(live, ref)
    md = model_drift(hio.read_or_empty(CFG["store"]["ledger"]), hio.read(CFG["store"]["raw"]), val_rmse, now)

    metrics, events = [], []
    for m, v in dd.items():
        metrics.append(
            {"metric": m, "drift_type": "data", "score": v["psi"], "threshold": D["psi_threshold"], "status": "ok"}
        )
        if v["psi"] >= D["psi_threshold"]:
            events.append(
                {
                    "metric": m,
                    "drift_type": "data",
                    "score": v["psi"],
                    "threshold": D["psi_threshold"],
                    "detail": "feature " + v["feature"],
                }
            )
    for m, v in md.items():
        ratio = v.get("ratio", float("nan"))
        metrics.append(
            {
                "metric": m,
                "drift_type": "model",
                "score": ratio,
                "threshold": D["model_ratio_threshold"],
                "status": v["status"],
            }
        )
        if v["status"] == "ok" and ratio >= D["model_ratio_threshold"]:
            events.append(
                {
                    "metric": m,
                    "drift_type": "model",
                    "score": ratio,
                    "threshold": D["model_ratio_threshold"],
                    "detail": "rmse %.2f over %d pairs" % (v["rmse"], v["pairs"]),
                }
            )
    hio.log_rows(CFG["store"]["drift_metrics"], metrics)

    update = {"drift_events": events}
    if events:
        action, train_time = act(events, state, now)
        for e in events:
            e["action_taken"] = action
        hio.log_rows(CFG["store"]["drift_log"], events)
        update["last_drift_train_time"] = train_time
    return update
