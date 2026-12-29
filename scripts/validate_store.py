import pandas as pd

from src.config import CFG
from src.store import hopsworks_io as hio

df = hio.read(CFG["store"]["features"])
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df = df.sort_values("timestamp").reset_index(drop=True)
print("rows:", len(df), "| range:", df["timestamp"].min(), "->", df["timestamp"].max())
print("duplicate timestamps:", df["timestamp"].duplicated().sum())
full = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h", tz="UTC")
print("missing hours:", len(full.difference(df["timestamp"])))
print("rows with empty targets:", df.filter(like="target_").isna().any(axis=1).sum(), "(expected about 24)")
for i in (500, 3000, 6000):  # hand check: target must equal the value 24h later
    t = df.iloc[i]
    fut = df[df["timestamp"] == t["timestamp"] + pd.Timedelta(hours=24)]
    print(
        t["timestamp"],
        "target_temperature =",
        t["target_temperature"],
        "| temperature 24h later =",
        fut["temperature"].values,
    )
