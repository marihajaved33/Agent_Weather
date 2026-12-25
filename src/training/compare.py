import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ROOT

df = pd.read_csv(ROOT / 'reports' / 'model_scores.csv')
test = df[df['split'] == 'test'].pivot(index='target', columns='model', values='rmse')
rel = test.div(test['naive'], axis=0)                       # below 1.0 means better than naive
rel.plot.bar(figsize=(12, 4.5))
plt.axhline(1, color='k', ls='--'); plt.ylabel('RMSE / naive RMSE (lower is better)'); plt.tight_layout()
out = ROOT / 'docs' / 'figures'; out.mkdir(parents=True, exist_ok=True)
plt.savefig(out / 'model_comparison.png', dpi=130)
print(test.round(3).to_string())
print('best model per target on the test set:'); print(test.idxmin(axis=1).to_string())