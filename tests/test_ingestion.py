from src.ingestion import openmeteo


def test_fetch_weather_parses(monkeypatch):
    fake = {
        "hourly": {
            "time": ["2025-01-01T00:00", "2025-01-01T01:00"],
            "temperature_2m": [10.0, 11.0],
            "relative_humidity_2m": [50, 55],
            "precipitation": [0.0, 0.2],
            "wind_speed_10m": [5.0, 6.0],
            "wind_direction_10m": [90, 100],
        }
    }
    monkeypatch.setattr(openmeteo, "get_json", lambda url, params=None: fake)
    df = openmeteo.fetch_weather(past_days=1)
    assert list(df.columns) == ["temperature", "humidity", "precip", "wind_speed", "wind_dir"]
    assert len(df) == 2 and df.index.tz is not None
