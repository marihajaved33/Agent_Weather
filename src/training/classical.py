from src.pipeline.columns import TARGETS
from src.training.data import kind
from src.training.metrics import circular_errors, scores, to_angle
from src.training.models import BASE_OF, NAMES, make, predict, tune_lgbm


def run_classical(train, val, test, feats, names=NAMES, tune=False):
    rows, fitted = [], {}
    for t in TARGETS:
        k = kind(t)
        y_tr = train[f"target_{t}"]
        for n in names:
            if n.endswith("_res") and t not in BASE_OF:
                continue
            if n == "lgbm" and tune:
                m, params = tune_lgbm(train[feats], y_tr, k)
                print("best lgbm params for", t, params)
            else:
                m = make(n, k, target=t).fit(train[feats], y_tr)
            fitted[(n, t)] = m
            for split_name, part in (("val", val), ("test", test)):
                p = predict(m, part[feats], k)
                rows.append({"model": n, "split": split_name, "target": t, **scores(part[f"target_{t}"], p, k)})
    return rows, fitted


def wind_rows(name, fitted, parts, feats):
    """Combine predicted sin and cos into an angle and score it with circular errors."""
    rows = []
    for split_name, part in parts:
        s = predict(fitted[(name, "wind_dir_sin")], part[feats], "reg")
        c = predict(fitted[(name, "wind_dir_cos")], part[feats], "reg")
        truth = to_angle(part["target_wind_dir_sin"], part["target_wind_dir_cos"])
        rows.append(
            {"model": name, "split": split_name, "target": "wind_dir_deg", **circular_errors(truth, to_angle(s, c))}
        )
    return rows
