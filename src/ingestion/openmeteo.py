import pandas as pd

from src.config import LAT, LON
from src.ingestion.http import get_json

WX_VARS = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "precipitation": "precip",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_dir",
}
AQ_VARS = {
    "us_aqi": "aqi_openmeteo",
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "nitrogen_dioxide": "no2",
    "ozone": "o3",
    "sulphur_dioxide": "so2",
    "carbon_monoxide": "co",
    "uv_index": "uv",
}


def _to_df(js, rename):
    df = pd.DataFrame(js["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"), utc=True)
    return df.rename(columns=rename).set_index("timestamp")


def _params(variables, start, end, past_days):
    p = {"latitude": LAT, "longitude": LON, "hourly": ",".join(variables), "timezone": "UTC"}
    if start:
        p.update({"start_date": start, "end_date": end})
    else:
        p.update({"past_days": past_days, "forecast_days": 1})
    return p


def fetch_weather(start=None, end=None, past_days=5):
    url = (
        "https://historical-forecast-api.open-meteo.com/v1/forecast"
        if start
        else "https://api.open-meteo.com/v1/forecast"
    )
    return _to_df(get_json(url, _params(WX_VARS, start, end, past_days)), WX_VARS)


def fetch_air_quality(start=None, end=None, past_days=5):
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    return _to_df(get_json(url, _params(AQ_VARS, start, end, past_days)), AQ_VARS)
