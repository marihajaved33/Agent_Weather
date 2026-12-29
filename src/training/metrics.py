import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score


def scores(y, p, kind="reg"):
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = {
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "r2": float(r2_score(y, p)),
    }
    if kind == "clf":
        out["auc"] = float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")
    return out


def to_angle(sin, cos):
    return np.degrees(np.arctan2(sin, cos)) % 360


def circular_errors(a, b):
    d = np.abs(np.asarray(a) - np.asarray(b)) % 360
    d = np.minimum(d, 360 - d)
    return {"rmse": float(np.sqrt(np.mean(d**2))), "mae": float(d.mean()), "r2": float("nan")}
