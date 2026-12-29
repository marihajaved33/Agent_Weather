import numpy as np
import pandas as pd

from src.pipeline.columns import BASE


def impute(df, history=None, short=3):
    """Documented strategy:
    1. gaps up to `short` hours: time interpolation (wind direction via sin/cos)
    2. precipitation gaps up to 2h: 0 if both neighbours are 0
    3. remaining gaps: median of the same hour and month
    4. last resort: forward then backward fill
    Flags imp_<col> mark filled values."""
    df = df.copy()
    miss = df[BASE].isna()

    rad = np.deg2rad(df["wind_dir"])
    s = np.sin(rad).interpolate(method="time", limit=short, limit_area="inside")
    c = np.cos(rad).interpolate(method="time", limit=short, limit_area="inside")
    df["wind_dir"] = np.rad2deg(np.arctan2(s, c)) % 360

    for col in BASE:
        if col not in ("wind_dir", "precip"):
            df[col] = df[col].interpolate(method="time", limit=short, limit_area="inside")

    prev, nxt = df["precip"].ffill(limit=2), df["precip"].bfill(limit=2)
    df.loc[df["precip"].isna() & (prev == 0) & (nxt == 0), "precip"] = 0

    ref = history if history is not None else df
    grp = [ref.index.hour, ref.index.month]
    key = pd.MultiIndex.from_arrays([df.index.hour, df.index.month])
    for col in BASE:
        if df[col].isna().any():
            med = ref.groupby(grp)[col].median()
            df[col] = df[col].fillna(pd.Series(med.reindex(key).to_numpy(), index=df.index))

    df[BASE] = df[BASE].ffill().bfill()
    for col in BASE:
        df["imp_" + col] = (miss[col] & df[col].notna()).astype(int)
    df["imputed_ratio"] = df[["imp_" + c for c in BASE]].mean(axis=1)
    return df
