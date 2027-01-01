from src.store import hopsworks_io as hio

NAMES = ['weather_raw', 'weather_features', 'forecast_ledger', 'forecast_ledger_state', 'agent_call_log',
         'drift_log', 'drift_metrics', 'alerts', 'weather_reports', 'promotion_log', 'model_scores']
for n in NAMES:
    fg = hio.fs().get_feature_group(n, version=1)
    if fg is None:
        print('skip', n)
        continue
    fg.statistics_config = {'enabled': False, 'histograms': False, 'correlations': False}
    fg.update_statistics_config()
    print('statistics off for', n)