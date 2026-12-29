import pandas as pd

from src.config import ROOT
from src.pipeline.columns import TARGETS
from src.training.data import kind, labelled, load_dataset
from src.training.metrics import circular_errors, scores, to_angle
from src.training.split import time_split


def naive_pred(df, t):
    if t == "rain":
        return (df["precip"] >= 0.1).astype(float).to_numpy()
    return df[t].to_numpy()


def naive_rows(val, test):
    rows = []
    for split_name, part in (("val", val), ("test", test)):
        for t in TARGETS:
            rows.append(
                {
                    "model": "naive",
                    "split": split_name,
                    "target": t,
                    **scores(part[f"target_{t}"], naive_pred(part, t), kind(t)),
                }
            )
        ang = circular_errors(
            to_angle(part["target_wind_dir_sin"], part["target_wind_dir_cos"]),
            to_angle(part["wind_dir_sin"], part["wind_dir_cos"]),
        )
        rows.append({"model": "naive", "split": split_name, "target": "wind_dir_deg", **ang})
    return rows


if __name__ == "__main__":
    df = labelled(load_dataset())
    _, val, test = time_split(df)
    out = pd.DataFrame(naive_rows(val, test))
    (ROOT / "reports").mkdir(exist_ok=True)
    out.to_csv(ROOT / "reports" / "baseline_scores.csv", index=False)
    print(out.round(3).to_string())
