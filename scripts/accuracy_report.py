import pandas as pd

from src.config import ROOT
from src.training.models import NAMES

d = pd.read_csv(ROOT / 'reports' / 'model_scores.csv')
val = d[(d['split'] == 'val') & d['model'].isin(NAMES)]
chosen = val.loc[val.groupby('target')['rmse'].idxmin(), ['target', 'model']]
test = d[d['split'] == 'test']
rows = []
for _, r in chosen.iterrows():
    t = test[test['target'] == r['target']]
    c, n = t[t['model'] == r['model']].iloc[0], t[t['model'] == 'naive'].iloc[0]
    rows.append({'target': r['target'], 'chosen_on_val': r['model'], 'rmse': c['rmse'], 'naive_rmse': n['rmse'],
                 'better_than_naive_pct': round(100 * (1 - c['rmse'] / n['rmse']), 1), 'mae': c['mae'], 'r2': c['r2']})
out = pd.DataFrame(rows)
print(out.round(3).to_string(index=False))
out.to_csv(ROOT / 'reports' / 'final_accuracy.csv', index=False)