import logging
import sys

import pandas as pd

from src.config import CFG
from src.ingestion.aqicn import fetch_aqicn_current
from src.ingestion.openmeteo import fetch_air_quality, fetch_weather
from src.pipeline.features import add_targets, build_features
from src.pipeline.fuse import fuse
from src.pipeline.impute import impute
from src.store import hopsworks_io as hio

log = logging.getLogger('hourly')
WARMUP = CFG['data']['warmup_hours']
LOOKBACK = CFG['data']['lookback_hours']


def aqicn_series(current, old_raw=None):
    '''Keep AQICN readings already stored (it has no history API) and add the newest one.'''
    old = hio.read_or_empty(CFG['store']['raw']) if old_raw is None else old_raw
    s = pd.Series(dtype=float)
    if old is not None and not old.empty and 'aqi_aqicn' in old:
        s = pd.Series(
            old['aqi_aqicn'].to_numpy(),
            index=pd.to_datetime(old['timestamp'], utc=True),
        ).dropna()
    if current is not None:
        parts = [p for p in (s[~s.index.isin(current.index)], current) if len(p)]
        s = pd.concat(parts) if parts else s
    return s


def _safe_upsert(store_key, df):
    fg_name = CFG['store'][store_key]
    prepared = hio.prep(df)
    if prepared.empty:
        log.error('nothing to write for %s (%s): empty DataFrame', store_key, fg_name)
        return False
    try:
        hio.upsert(fg_name, prepared)
        return True
    except Exception as exc:                      # changed: was OSError only
        log.error('Hopsworks write failed for %s (%s): %s', store_key, fg_name, exc)
        return False


def run():
    now = pd.Timestamp.now(tz='UTC').floor('h')
    weather, air = fetch_weather(past_days=6), fetch_air_quality(past_days=6)
    try:
        current = fetch_aqicn_current()
    except Exception as e:
        log.warning('AQICN failed, continuing with Open-Meteo only: %s', e)
        current = None

    old_raw = hio.read_or_empty(CFG['store']['raw'])
    df = fuse(weather, air, aqicn_series(current, old_raw=old_raw))
    df = df[df.index <= now].tail(LOOKBACK)          # drop future model hours, keep 96h
    if len(df) <= WARMUP:                            # new: refuse to write rows with empty features
        log.error('only %d hourly rows fetched (need more than %d); aborting', len(df), WARMUP)
        return False
    df = impute(df)

    raw_slice = df.iloc[WARMUP:]
    feats = add_targets(build_features(df)).iloc[WARMUP:]

    raw_ok = _safe_upsert('raw', raw_slice)
    feats_ok = _safe_upsert('features', feats)
    log.info('ingested %d feature rows up to %s (raw_ok=%s, feats_ok=%s)',
             len(feats), feats.index.max(), raw_ok, feats_ok)
    return raw_ok and feats_ok


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if not run():
        sys.exit(1)                                  # new: makes GitHub Actions turn red on failure