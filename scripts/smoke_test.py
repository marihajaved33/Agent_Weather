import requests

from src.config import CFG, LAT, LON, env


def check(name, fn):
    try:
        print(f"[OK]   {name}:", fn())
    except Exception as e:
        print(f"[FAIL] {name}:", e)


def weather():
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        timeout=30,
        params={"latitude": LAT, "longitude": LON, "hourly": "temperature_2m", "forecast_days": 1},
    )
    r.raise_for_status()
    return r.json()["hourly"]["temperature_2m"][:3]


def air():
    r = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        timeout=30,
        params={"latitude": LAT, "longitude": LON, "hourly": "us_aqi,pm2_5,uv_index", "forecast_days": 1},
    )
    r.raise_for_status()
    return r.json()["hourly"]["us_aqi"][:3]


def aqicn():
    r = requests.get(f"https://api.waqi.info/feed/geo:{LAT};{LON}/", params={"token": env("AQICN_TOKEN")}, timeout=30)
    js = r.json()
    assert js["status"] == "ok", js
    return js["data"]["aqi"]


def groq():
    from groq import Groq

    c = Groq(api_key=env("GROQ_API_KEY"))
    out = c.chat.completions.create(
        model=CFG["llm"]["primary"], max_tokens=5, messages=[{"role": "user", "content": "Say OK"}]
    )
    return out.choices[0].message.content


def hops():
    import hopsworks

    return hopsworks.login(api_key_value=env("HOPSWORKS_API_KEY")).name


if __name__ == "__main__":
    for n, f in [
        ("Open-Meteo weather", weather),
        ("Open-Meteo air quality", air),
        ("AQICN", aqicn),
        ("Groq", groq),
        ("Hopsworks", hops),
    ]:
        check(n, f)
