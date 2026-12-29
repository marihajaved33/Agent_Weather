import numpy as np
import pandas as pd


def fuse(weather, air, aqicn=None):
    """Join sources on a complete hourly UTC grid. aqicn is an optional Series of AQICN readings."""
    df = weather.join(air, how="outer")
    idx = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC", name="timestamp")
    df = df.reindex(idx)
    df["aqi_aqicn"] = aqicn.reindex(df.index) if aqicn is not None else np.nan
    # fusion policy: average the two AQI sources when both exist, else use whichever exists
    df["aqi"] = df[["aqi_openmeteo", "aqi_aqicn"]].mean(axis=1)
    return df
