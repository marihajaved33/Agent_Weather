# %% setup
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller

from src.config import CFG, ROOT
from src.store import hopsworks_io as hio

FIG = ROOT / 'docs' / 'figures' / 'eda'
FIG.mkdir(parents=True, exist_ok=True)
df = hio.read(CFG['store']['features'])
df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
df = df.sort_values('timestamp').set_index('timestamp')
METRICS = ['aqi', 'temperature', 'precip', 'humidity', 'uv', 'wind_speed', 'wind_dir']


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f'{name}.png', dpi=130)
    plt.close()


# %% summary and missingness
print(df[METRICS].describe().T)
print('imputed share per column:')
print(df.filter(like='imp_').mean().sort_values(ascending=False).head(10))
print('overall imputed ratio:', df['imputed_ratio'].mean())

# %% per-metric figures: distribution, time series, hour and month patterns, ACF/PACF
for m in METRICS:
    s = df[m]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    sns.histplot(s, bins=50, ax=ax[0]); ax[0].set_title(f'{m} distribution')
    s.plot(ax=ax[1], lw=0.5); ax[1].set_title(f'{m} over time')
    save(f'{m}_dist_series')

    if m != 'wind_dir':                          # circular variable: mean by hour is not meaningful
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
        s.groupby(s.index.hour).mean().plot(ax=ax[0], title=f'{m} by hour (UTC)')
        s.groupby(s.index.month).mean().plot(ax=ax[1], marker='o', title=f'{m} by month')
        save(f'{m}_hour_month')

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    plot_acf(s.dropna(), lags=72, ax=ax[0]); plot_pacf(s.dropna(), lags=48, ax=ax[1], method='ywm')
    save(f'{m}_acf_pacf')

    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1
    outliers = int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum())
    adf_p = adfuller(s.dropna().iloc[-2000:])[1]
    print(f'{m}: outliers (3 x IQR) = {outliers}, ADF p-value = {adf_p:.4f} (p < 0.05 suggests stationary)')

# %% wind rose
ax = plt.subplot(projection='polar')
ax.hist(np.deg2rad(df['wind_dir']), bins=16)
ax.set_theta_zero_location('N'); ax.set_theta_direction(-1); ax.set_title('Wind direction')
save('wind_dir_rose')

# %% [markdown]
# ## Insights (write 2-3 sentences per metric here, after looking at the figures)
# - AQI: ...
# %% cross-metric correlation
cols = METRICS[:-1] + ['pm2_5', 'pm10', 'no2', 'o3', 'so2', 'co']
plt.figure(figsize=(9, 7))
sns.heatmap(df[cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
save('correlation_heatmap')

# %% lagged correlations between key pairs
def lagged(a, b, lags=range(0, 49, 6)):
    return {lag: round(df[a].corr(df[b].shift(lag)), 3) for lag in lags}

for a, b in [('wind_speed', 'pm2_5'), ('temperature', 'humidity'), ('precip', 'pm2_5')]:
    print(a, 'vs lagged', b, lagged(a, b))

# %% special cases: zero-inflated rain, AQI categories, imputation effect
print('share of dry hours:', (df['precip'] == 0).mean())
print(pd.cut(df['aqi'], [0, 50, 100, 150, 200, 300, 500]).value_counts().sort_index())
for m in ['temperature', 'aqi']:
    print(df.groupby(f'imp_{m}')[m].describe())          # imputed (1) versus original (0)
print('skew of aqi:', df['aqi'].skew(), '| log1p skew:', np.log1p(df['aqi']).skew())

# %% quick feature importance by mutual information
from sklearn.feature_selection import mutual_info_regression
from src.training.data import feature_cols

feats = feature_cols(df)
sample = df.dropna(subset=['target_temperature']).sample(3000, random_state=0)
for t in ['temperature', 'aqi']:
    mi = mutual_info_regression(sample[feats].fillna(sample[feats].median()), sample[f'target_{t}'], random_state=0)
    print(t, pd.Series(mi, index=feats).sort_values(ascending=False).head(12))

# %% write the final feature list
import yaml
yaml.safe_dump({'features': feats}, open(ROOT / 'config' / 'features.yaml', 'w'))