from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAMES = ['ridge', 'rf', 'lgbm']


def make(name, kind):
    clf = kind == 'clf'
    if name == 'ridge':
        est = LogisticRegression(max_iter=500) if clf else Ridge(alpha=1.0)
        return Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()), ('m', est)])
    if name == 'rf':
        cls = RandomForestClassifier if clf else RandomForestRegressor
        est = cls(n_estimators=150, max_depth=16, max_features=0.5, min_samples_leaf=3, n_jobs=-1, random_state=42)
        return Pipeline([('imp', SimpleImputer(strategy='median')), ('m', est)])
    if name == 'lgbm':
        cls = LGBMClassifier if clf else LGBMRegressor
        return cls(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, random_state=42, verbose=-1)
    raise ValueError(name)


def predict(model, X, kind):
    return model.predict_proba(X)[:, 1] if kind == 'clf' else model.predict(X)


def tune_lgbm(X, y, kind):
    '''Light hyper-parameter search with time-series cross-validation (no shuffling).'''
    grid = {'num_leaves': [15, 31, 63], 'learning_rate': [0.03, 0.05, 0.1],
            'n_estimators': [200, 400, 600], 'min_child_samples': [10, 20, 50]}
    scoring = 'roc_auc' if kind == 'clf' else 'neg_root_mean_squared_error'
    s = RandomizedSearchCV(make('lgbm', kind), grid, n_iter=8, cv=TimeSeriesSplit(3),
                           scoring=scoring, random_state=0, n_jobs=1)
    s.fit(X, y)
    return s.best_estimator_, s.best_params_