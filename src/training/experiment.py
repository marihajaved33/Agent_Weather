import argparse

import pandas as pd
from src.training.models import predict
from src.training.metrics import scores 
from src.training.statistical import sarimax_scores, SERIES
from src.config import ROOT
from src.training.lstm import lstm_features, lstm_rows, run_lstm
from src.training.baseline import naive_rows
from src.training.classical import run_classical, wind_rows
from src.training.data import feature_cols, labelled, load_dataset
from src.training.models import NAMES
from src.training.split import time_split


def main(tune=False):
    full = load_dataset()
    df = labelled(full)
    feats = feature_cols(df)
    train, val, test = time_split(df)
    rows = naive_rows(val, test)
    r, fitted = run_classical(train, val, test, feats, tune=tune)
    rows += r
    for n in NAMES:
        rows += wind_rows(n, fitted, (('val', val), ('test', test)), feats)
        sar_rows, origins = sarimax_scores(full, test.index.min(), n_origins=60, step=7)
    rows += sar_rows
    # score every other model on exactly the same origins so the comparison is fair
    sub = test.loc[test.index.isin(origins)]
    for t in SERIES:
        y = sub[f'target_{t}']
        for n in NAMES:
            rows.append({'model': n, 'split': 'test_origins', 'target': t,
                         **scores(y, predict(fitted[(n, t)], sub[feats], 'reg'), 'reg')})
        rows.append({'model': 'naive', 'split': 'test_origins', 'target': t, **scores(y, sub[t], 'reg')})
        pred, _ = run_lstm(df, train, val, test, lstm_features(feats))
    rows += lstm_rows(pred, test)

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / 'reports' / 'model_scores.csv', index=False)
    test_tbl = out[out['split'] == 'test'].pivot(index='target', columns='model', values='rmse')
    print('TEST RMSE by model'); print(test_tbl.round(3).to_string())
    print('models beating naive:'); print((test_tbl.lt(test_tbl['naive'], axis=0)).sum().to_string())
    sub_tbl = out[out['split'] == 'test_origins'].pivot(index='target', columns='model', values='rmse')
    print('TEST RMSE on daily forecast origins (fair comparison with SARIMAX)')
    print(sub_tbl.round(3).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--tune', action='store_true')
    main(ap.parse_args().tune)
