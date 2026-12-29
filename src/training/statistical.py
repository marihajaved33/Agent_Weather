import logging
import warnings

import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore", category=ConvergenceWarning)
from src.training.metrics import scores

log = logging.getLogger(__name__)
SERIES = ["temperature", "humidity", "uv", "aqi", "wind_speed", "precip"]


def sarimax_scores(full, test_start, n_origins=None, train_days=45, step=24):
    """Seasonal ARIMA (period 24). Uses plain arrays so statsmodels needs no time index."""
    origins = pd.date_range(test_start, full.index.max() - pd.Timedelta(hours=24), freq=f"{step}h")
    if n_origins:
        origins = origins[:n_origins]
    rows = []
    for col in SERIES:
        try:
            s = full[col].asfreq("h").interpolate(limit_direction="both")
            t0 = test_start - pd.Timedelta(days=train_days)
            train = s[(s.index >= t0) & (s.index < test_start)].to_numpy()
            res = SARIMAX(
                train,
                order=(2, 0, 1),
                seasonal_order=(1, 0, 1, 24),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=50)
            y_true, y_pred = [], []
            for o in origins:
                seen = s[(s.index >= test_start) & (s.index <= o)].to_numpy()
                y_pred.append(float(res.extend(seen).forecast(24)[-1]))
                y_true.append(float(s.loc[o + pd.Timedelta(hours=24)]))
            rows.append({"model": "sarimax", "split": "test_origins", "target": col, **scores(y_true, y_pred)})
        except Exception as e:
            log.warning("SARIMAX failed for %s: %s", col, e)
    return rows, origins
