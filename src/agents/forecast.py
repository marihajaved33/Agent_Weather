import logging

import pandas as pd

from src.config import CFG
from src.pipeline.columns import TARGETS
from src.store import hopsworks_io as hio
from src.training import registry
from src.training.metrics import to_angle
from src.training.models import predict

log = logging.getLogger(__name__)
_cache = {}
METRIC_TARGET = {
    "aqi": "aqi",
    "temperature": "temperature",
    "precip": "precip",
    "rain_prob": "rain",
    "humidity": "humidity",
    "uv": "uv",
    "wind_speed": "wind_speed",
    "wind_dir": "wind_dir_sin",
}


def _model(target):
    if target not in _cache:
        _cache[target] = registry.load(f"aw_{target}")
    return _cache[target]


def make_forecast(latest):
    raw = {}
    for t in TARGETS:
        model, meta, ver = _model(t)
        X = latest[meta["features"]].astype(float).to_frame().T
        raw[t] = (float(predict(model, X, meta["kind"])[0]), meta["family"], ver)
    f = {t: v[0] for t, v in raw.items()}
    result = {
        "aqi": max(f["aqi"], 0.0),
        "temperature": f["temperature"],
        "precip": max(f["precip"], 0.0),
        "rain_prob": min(max(f["rain"], 0.0), 1.0),
        "humidity": min(max(f["humidity"], 0.0), 100.0),
        "uv": max(f["uv"], 0.0),
        "wind_speed": max(f["wind_speed"], 0.0),
        "wind_dir": float(to_angle(f["wind_dir_sin"], f["wind_dir_cos"])),
    }
    return result, raw


def forecast_node(state):
    feats = hio.read(CFG["store"]["features"])
    feats["timestamp"] = pd.to_datetime(feats["timestamp"], utc=True)
    latest = feats.sort_values("timestamp").iloc[-1]
    made_at = latest["timestamp"]
    target_time = made_at + pd.Timedelta(hours=24)
    result, raw = make_forecast(latest)
    rows = [
        {
            "rec_id": f"{made_at:%Y%m%d%H}_{metric}",
            "metric": metric,
            "forecast": result[metric],
            "model_name": raw[tgt][1],
            "model_version": int(raw[tgt][2]),
            "made_at": made_at,
            "target_time": target_time,
            "ts": made_at,
        }
        for metric, tgt in METRIC_TARGET.items()
    ]
    hio.log_rows(CFG["store"]["ledger"], rows)
    log.info("forecast for %s: %s", target_time, {k: round(v, 2) for k, v in result.items()})
    return {"forecast": result, "forecast_target_time": target_time.isoformat()}
