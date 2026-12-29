import numpy as np
import pandas as pd

from src.pipeline.columns import BASE
from src.pipeline.features import build_features
from src.pipeline.impute import impute


def make_df(n=200):
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC", name="timestamp")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.random(n) * 10 for c in BASE}, index=idx)
    df["wind_dir"] = df["wind_dir"] * 36
    return df


def test_short_gap_interpolated():
    df = make_df()
    df.iloc[10:12, df.columns.get_loc("temperature")] = np.nan
    out = impute(df)
    assert out["temperature"].notna().all() and out["imp_temperature"].sum() == 2


def test_long_gap_filled_and_flagged():
    df = make_df()
    df.iloc[20:30, df.columns.get_loc("aqi")] = np.nan
    out = impute(df)
    assert out["aqi"].notna().all() and out["imp_aqi"].sum() == 10


def test_no_leakage_in_features():
    df = make_df()
    f1 = build_features(df)
    df2 = df.copy()
    df2.iloc[150:, df2.columns.get_loc("temperature")] += 50
    f2 = build_features(df2)
    pd.testing.assert_frame_equal(f1.iloc[:150], f2.iloc[:150])
