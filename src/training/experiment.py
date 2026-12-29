import argparse
import warnings

import pandas as pd

from src.config import ROOT
from src.training.baseline import naive_rows
from src.training.classical import run_classical, wind_rows
from src.training.data import feature_cols, labelled, load_dataset
from src.training.lstm import lstm_features, lstm_rows, run_lstm
from src.training.metrics import scores
from src.training.models import NAMES, predict
from src.training.split import time_split
from src.training.statistical import SERIES, sarimax_scores

warnings.filterwarnings("ignore")


def main(tune=False):
    full = load_dataset()
    df = labelled(full)
    feats = feature_cols(df)
    train, val, test = time_split(df)

    rows = naive_rows(val, test)
    r, fitted = run_classical(train, val, test, feats, tune=tune)
    rows += r
    for n in NAMES:
        if (n, "wind_dir_sin") in fitted and (n, "wind_dir_cos") in fitted:
            rows += wind_rows(n, fitted, (("val", val), ("test", test)), feats)

    # SARIMAX, run once; origins every 7 hours so they cover every hour of the day
    sar_rows, origins = sarimax_scores(full, test.index.min(), n_origins=60, step=7)
    rows += sar_rows
    sub = test.loc[test.index.isin(origins)]
    for t in SERIES:
        y = sub[f"target_{t}"]
        for n in NAMES:
            if (n, t) not in fitted:  # e.g. precip has no change-based model
                continue
            rows.append(
                {
                    "model": n,
                    "split": "test_origins",
                    "target": t,
                    **scores(y, predict(fitted[(n, t)], sub[feats], "reg"), "reg"),
                }
            )
        rows.append({"model": "naive", "split": "test_origins", "target": t, **scores(y, sub[t], "reg")})

    # LSTM
    pred, _ = run_lstm(df, train, val, test, lstm_features(feats))
    rows += lstm_rows(pred, test)

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports" / "model_scores.csv", index=False)

    test_tbl = out[out["split"] == "test"].pivot(index="target", columns="model", values="rmse")
    print("TEST RMSE by model")
    print(test_tbl.round(3).to_string())
    skill = test_tbl.drop(columns="naive").div(test_tbl["naive"], axis=0)
    print("best model per target and its RMSE as a fraction of naive (below 1.0 beats naive):")
    print(pd.DataFrame({"best": skill.idxmin(axis=1), "ratio_to_naive": skill.min(axis=1).round(3)}).to_string())

    sub_tbl = out[out["split"] == "test_origins"].pivot(index="target", columns="model", values="rmse")
    print("TEST RMSE on forecast origins (fair comparison with SARIMAX)")
    print(sub_tbl.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    main(ap.parse_args().tune)
