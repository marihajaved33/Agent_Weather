import pandas as pd

from src.config import CFG
from src.pipeline.columns import TARGETS
from src.store import hopsworks_io as hio


def load_dataset():
    df = hio.read(CFG["store"]["features"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").set_index("timestamp")


def feature_cols(df):
    skip = {"ts_key", "aqi_aqicn", "aqi_openmeteo"}
    cols = [c for c in df.columns if c not in skip and not c.startswith(("target_", "imp_"))]
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]


def labelled(df):
    """Rows whose 24h targets are known (drops the newest 24 hours)."""
    return df.dropna(subset=[f"target_{t}" for t in TARGETS])


def kind(target):
    return "clf" if target == "rain" else "reg"
