import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# target -> column holding its current value (precip and rain are not modelled as changes)
BASE_OF = {
    "aqi": "aqi",
    "temperature": "temperature",
    "humidity": "humidity",
    "uv": "uv",
    "wind_speed": "wind_speed",
    "wind_dir_sin": "wind_dir_sin",
    "wind_dir_cos": "wind_dir_cos",
}
NAMES = ["ridge", "rf", "lgbm", "ridge_res", "rf_res", "lgbm_res"]


class ResidualModel:
    """Learns the change from the current value, then adds the current value back."""

    def __init__(self, model, base_col):
        self.model, self.base_col = model, base_col

    def fit(self, X, y):
        self.model.fit(X, np.asarray(y, float) - X[self.base_col].to_numpy(float))
        return self

    def predict(self, X):
        return self.model.predict(X) + X[self.base_col].to_numpy(float)


def _make_base(name, kind):
    clf = kind == "clf"
    if name == "ridge":
        est = LogisticRegression(max_iter=500) if clf else Ridge(alpha=10.0)
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", est)])
    if name == "rf":
        cls = RandomForestClassifier if clf else RandomForestRegressor
        est = cls(n_estimators=100, max_depth=12, max_features=0.5, min_samples_leaf=5, n_jobs=-1, random_state=42)
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("m", est)])
    if name == "lgbm":
        cls = LGBMClassifier if clf else LGBMRegressor
        return cls(
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
        )
    raise ValueError(name)


def make(name, kind, target=None):
    if name.endswith("_res"):
        return ResidualModel(_make_base(name[:-4], kind), BASE_OF[target])
    return _make_base(name, kind)


def predict(model, X, kind):
    return model.predict_proba(X)[:, 1] if kind == "clf" else model.predict(X)


def tune_lgbm(X, y, kind):
    grid = {
        "num_leaves": [7, 15, 31],
        "learning_rate": [0.02, 0.03, 0.05],
        "n_estimators": [300, 600, 900],
        "min_child_samples": [20, 40, 80],
    }
    scoring = "roc_auc" if kind == "clf" else "neg_root_mean_squared_error"
    s = RandomizedSearchCV(
        make("lgbm", kind), grid, n_iter=8, cv=TimeSeriesSplit(3), scoring=scoring, random_state=0, n_jobs=1
    )
    s.fit(X, y)
    return s.best_estimator_, s.best_params_
