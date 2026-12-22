import argparse
import logging
import time

import pandas as pd

from src.config import CFG
from src.ingestion.openmeteo import fetch_air_quality, fetch_weather
from src.pipeline.features import add_targets, build_features
from src.pipeline.fuse import fuse
from src.pipeline.impute import impute
from src.store import hopsworks_io as hio

log = logging.getLogger('backfill')


def run(months):
    end = pd.Timestamp.now(tz='UTC').floor('D') - pd.Timedelta(hours=1)      # yesterday 23:00
    start = (end - pd.DateOffset(months=months)).floor('D')
    weather_parts, air_parts = [], []
    cur = start
    while cur <= end:
        stop = min(cur + pd.Timedelta(days=89), end)
        s, e = cur.strftime('%Y-%m-%d'), stop.strftime('%Y-%m-%d')
        log.info('fetching %s to %s', s, e)
        weather_parts.append(fetch_weather(s, e))
        air_parts.append(fetch_air_quality(s, e))
        time.sleep(1)                                                         # be polite to the API
        cur = stop + pd.Timedelta(days=1)

    w, a = pd.concat(weather_parts), pd.concat(air_parts)
    w, a = w[~w.index.duplicated()], a[~a.index.duplicated()]
    df = fuse(w, a)
    df = impute(df[df.index <= end])
    feats = add_targets(build_features(df)).iloc[CFG['data']['warmup_hours']:]
    hio.upsert(CFG['store']['raw'], hio.prep(df.iloc[CFG['data']['warmup_hours']:]))
    hio.upsert(CFG['store']['features'], hio.prep(feats))
    log.info('backfilled %d rows', len(feats))


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    ap = argparse.ArgumentParser()
    ap.add_argument('--months', type=int, default=CFG['data']['history_months'])
    run(ap.parse_args().months)