import logging
import time
import uuid

import hopsworks
import pandas as pd

from src.config import env

log = logging.getLogger(__name__)
_project = None


def project():
    global _project
    if _project is None:
        _project = hopsworks.login(api_key_value=env("HOPSWORKS_API_KEY"))
    return _project


def fs():
    return project().get_feature_store()


def prep(df):
    """Make a DataFrame Hopsworks-ready: UTC timestamp column plus integer primary key ts_key."""
    df = df.copy()
    if "timestamp" not in df.columns:
        df = df.reset_index()
    ts = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("us")
    df["timestamp"] = ts
    df["ts_key"] = (df["timestamp"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    return df


def upsert(name, df, pk=None, event_time="timestamp", wait=True, version=1, retries=2):
    if df is None or df.empty:
        log.warning("skipping upsert for %s v%s: empty DataFrame", name, version)
        return

    fg = fs().get_or_create_feature_group(
        name=name,
        version=version,
        primary_key=pk or ["ts_key"],
        event_time=event_time,
        description=name,
        time_travel_format="HUDI",
        stream=True,
    )

    last_exc = None
    for attempt in range(1, retries + 2):
        try:
            fg.insert(df, write_options={"wait_for_job": wait})
            log.info("inserted %d rows into %s", len(df), name)
            return
        except Exception as exc:
            last_exc = exc
            log.warning("upsert attempt %d/%d failed for %s v%s: %s", attempt, retries + 1, name, version, exc)
            if attempt <= retries:
                time.sleep(2 * attempt)
    raise last_exc  # fail loudly so a failed write is never mistaken for success


def read(name, version=1, tries=3):
    fg = fs().get_feature_group(name, version=version)
    if fg is None:
        raise RuntimeError(f"feature group {name} v{version} does not exist yet")
    last = None
    for attempt in range(tries):
        try:
            return fg.read()
        except Exception as e:
            last = e
            log.warning("read of %s failed (%s), retry %d/%d", name, str(e)[:120], attempt + 1, tries)
            time.sleep(20 * (attempt + 1))
    raise last


def read_or_empty(name, version=1):
    try:
        return read(name, version)
    except Exception as e:
        log.warning("could not read %s: %s", name, e)
        return pd.DataFrame()


def log_rows(name, rows, wait=False):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["ts"] = pd.Timestamp.now(tz="UTC") if "ts" not in df else pd.to_datetime(df["ts"], utc=True)
    if "rec_id" not in df:
        df["rec_id"] = [uuid.uuid4().hex for _ in range(len(df))]
    upsert(name, df, pk=["rec_id"], event_time="ts", wait=wait)
