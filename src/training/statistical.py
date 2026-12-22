import logging

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.training.metrics import scores

log = logging.getLogger(__name__)
SERIES = ['temperature', 'humidity', 'uv', 'aqi', 'wind_speed', 'precip']


def sarimax_scores(full, test_start, n_origins=None, train_days=60, step=24):
    '''full: DataFrame with hourly index and the raw metric columns (all rows).
    Returns (rows, origins). The 24h-ahead target of origin o is the value at o + 24h.'''
    origins = pd.date_range(test_start, full.index.max() - pd.Timedelta(hours=24), freq=f'{step}h')
    if n_origins:
        origins = origins[:n_origins]
    rows = []
    for col in SERIES:
        try:
            s = full[col].asfreq('h')
            train = s[(s.index < test_start) & (s.index >= test_start - pd.Timedelta(days=train_days))]
            res = SARIMAX(train, order=(2, 0, 1), seasonal_order=(1, 0, 1, 24),
                          enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=60)
            y_true, y_pred = [], []
            for o in origins:
                seen = s[(s.index >= train.index[-1] + pd.Timedelta(hours=1)) & (s.index <= o)]
                r = res.extend(seen) if len(seen) else res
                y_pred.append(float(r.forecast(24).iloc[-1]))
                y_true.append(float(s.loc[o + pd.Timedelta(hours=24)]))
            rows.append({'model': 'sarimax', 'split': 'test_origins', 'target': col, **scores(y_true, y_pred)})
        except Exception as e:
            log.warning('SARIMAX failed for %s: %s', col, e)
    return rows, origins