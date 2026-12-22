# %% predicted vs actual
import matplotlib.pyplot as plt
from src.training.data import feature_cols, labelled, load_dataset
from src.training.models import make
from src.training.split import time_split

df = labelled(load_dataset()); feats = feature_cols(df)
train, val, test = time_split(df)
for t in ['temperature', 'aqi', 'humidity', 'wind_speed']:
    m = make('lgbm', 'reg').fit(train[feats], train[f'target_{t}'])
    last = test.tail(24 * 7)
    plt.figure(figsize=(11, 3))
    plt.plot(last.index, last[f'target_{t}'], label='actual'); plt.plot(last.index, m.predict(last[feats]), label='lightgbm')
    plt.title(f'{t}: 24h-ahead forecast vs actual (last 7 days of test)'); plt.legend(); plt.tight_layout()
    plt.savefig(f'docs/figures/pred_vs_actual_{t}.png', dpi=130); plt.close()