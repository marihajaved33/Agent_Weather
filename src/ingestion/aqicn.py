import pandas as pd

from src.config import LAT, LON, env
from src.ingestion.http import get_json


def fetch_aqicn_current():
    js = get_json(f"https://api.waqi.info/feed/geo:{LAT};{LON}/", {"token": env("AQICN_TOKEN")})
    if js.get("status") != "ok":
        raise RuntimeError(f"AQICN error: {js}")
    value = float(js["data"]["aqi"])
    ts = pd.Timestamp.now(tz="UTC").floor("h")
    return pd.Series([value], index=pd.DatetimeIndex([ts], name="timestamp"), name="aqi_aqicn")
