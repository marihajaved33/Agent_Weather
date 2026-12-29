from src.agents.alert import alert_node
from src.agents.llm import flush_calls

F = {
    "aqi": 230,
    "temperature": 42,
    "humidity": 40,
    "precip": 0.0,
    "rain_prob": 0.1,
    "uv": 9,
    "wind_speed": 15,
    "wind_dir": 90,
}
out = alert_node({"forecast": F, "forecast_target_time": "demo"})
for r in out["new_alerts"]:
    print(r["rule"], r["severity"], r["source"], "|", r["general_public"])
flush_calls()
