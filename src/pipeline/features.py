import numpy as np
import pandas as pd

from src.pipeline.columns import BASE, KEY

LAGS = [1, 3, 6, 12, 24, 48]
WINDOWS = [3, 6, 12, 24]


def build_features(df):
    '''Uses only past and current values (no leakage). First 48 rows are warm-up rows with NaNs.'''
    out = df.copy()
    idx = out.index
    out['hour'] = idx.hour
    out['dow'] = idx.dayofweek
    out['month'] = idx.month
    out['doy'] = idx.dayofyear
    out['hour_sin'] = np.sin(2 * np.pi * idx.hour / 24)
    out['hour_cos'] = np.cos(2 * np.pi * idx.hour / 24)
    out['month_sin'] = np.sin(2 * np.pi * idx.month / 12)
    out['month_cos'] = np.cos(2 * np.pi * idx.month / 12)
    rad = np.deg2rad(out['wind_dir'])
    out['wind_dir_sin'] = np.sin(rad)
    out['wind_dir_cos'] = np.cos(rad)

    new = {}
    for c in KEY:
        s = out[c]
        for lag in LAGS:
            new[f'{c}_lag_{lag}h'] = s.shift(lag)
        for d in (1, 3, 24):
            new[f'{c}_diff_{d}h'] = s.diff(d)
        for w in WINDOWS:
            r = s.rolling(w, min_periods=w)
            new[f'{c}_roll_mean_{w}h'] = r.mean()
            new[f'{c}_roll_std_{w}h'] = r.std()
            new[f'{c}_roll_min_{w}h'] = r.min()
            new[f'{c}_roll_max_{w}h'] = r.max()
    new['pm_ratio'] = out['pm2_5'] / out['pm10'].replace(0, np.nan)
    new['temp_x_hum'] = out['temperature'] * out['humidity'] / 100
    return pd.concat([out, pd.DataFrame(new, index=idx)], axis=1)


def add_targets(df, horizon=24):
    '''target_<name> = value 24 hours ahead. The newest 24 rows get NaN targets (forecast-only rows).'''
    out = df.copy()
    for t in ['aqi', 'temperature', 'precip', 'humidity', 'uv', 'wind_speed', 'wind_dir_sin', 'wind_dir_cos']:
        out[f'target_{t}'] = out[t].shift(-horizon)
    future_rain = out['precip'].shift(-horizon)
    out['target_rain'] = (future_rain >= 0.1).astype(float).where(future_rain.notna())
    return out