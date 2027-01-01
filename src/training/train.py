import argparse
import logging

import pandas as pd

from src.config import CFG, ROOT
from src.pipeline.columns import TARGETS
from src.store import hopsworks_io as hio
from src.training import registry
from src.training.baseline import naive_rows
from src.training.classical import run_classical, wind_rows
from src.training.data import feature_cols, kind, labelled, load_dataset
from src.training.lstm import lstm_features, lstm_rows, run_lstm
from src.training.models import NAMES
from src.training.split import time_split
from src.training.statistical import sarimax_scores

log = logging.getLogger("train")


def run(trigger="daily"):
    full = load_dataset()
    df = labelled(full)
    feats = feature_cols(df)
    train, val, test = time_split(df)
    log.info("rows: train %d, val %d, test %d", len(train), len(val), len(test))

    rows = naive_rows(val, test)
    r, fitted = run_classical(train, val, test, feats)
    rows += r
    for n in NAMES:
        rows += wind_rows(n, fitted, (("val", val), ("test", test)), feats)

    fast = trigger in ("daily", "drift")  # keep CI runs short
    try:
        sar, origins = sarimax_scores(
            full, test.index.min(), n_origins=7 if fast else None, train_days=30 if fast else 60
        )
        rows += sar
    except Exception as e:
        log.warning("SARIMAX skipped: %s", e)
    try:
        pred, pack = run_lstm(df, train, val, test, lstm_features(feats), epochs=15 if fast else 30)
        rows += lstm_rows(pred, test)
        if trigger == "manual":
            registry.save(
                "aw_lstm_all",
                pack,
                {"features": lstm_features(feats), "win": pack["win"], "targets": TARGETS},
                {"n_targets": float(len(TARGETS))},
            )
    except Exception as e:
        log.warning("LSTM skipped: %s", e)

    results = pd.DataFrame(rows)
    results.to_csv(ROOT / "reports" / "model_scores.csv", index=False)
    hio.log_rows(
        CFG["store"]["scores"],
        [
            {
                "model_name": x["model"],
                "eval_set": x["split"],
                "target_name": x["target"],
                "rmse": x["rmse"],
                "mae": x["mae"],
                "r2": x["r2"],
                "trigger_type": trigger,
            }
            for x in rows
        ],
    )

    promo, val_rmse = [], {}
    for t in TARGETS:
        k = kind(t)
        v = results[(results["split"] == "val") & (results["target"] == t) & results["model"].isin(NAMES)]
        best = v.sort_values("rmse").iloc[0]["model"]
        rec, ref = registry.maybe_promote(t, best, fitted[(best, t)], feats, val, k, trigger=trigger, force=(trigger == 'manual'))
        promo.append(rec)
        val_rmse[t] = float(ref)
        log.info('%s: %s -> %s', t, best, rec['decision'])
    registry.save_reference(df.tail(24 * 90), feats, val_rmse)
    hio.log_rows(CFG['store']['promotion'], promo)
    pd.DataFrame(promo).to_csv(ROOT / 'reports' / 'promotion_log.csv', index=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument('--trigger', default='manual', choices=['manual', 'daily', 'drift'])
    run(ap.parse_args().trigger)
