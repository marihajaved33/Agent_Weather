from src.config import CFG
from src.store import hopsworks_io as hio

for key in ("raw", "features"):
    df = hio.read(CFG["store"][key])
    print(key, len(df), "rows,", df["timestamp"].duplicated().sum(), "duplicates")
