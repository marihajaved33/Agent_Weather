from src.agents import alert as alert_mod
from src.agents.rules import check

F = {
    "aqi": 180,
    "temperature": 41,
    "humidity": 50,
    "precip": 0.0,
    "rain_prob": 0.1,
    "uv": 3,
    "wind_speed": 10,
    "wind_dir": 90,
}


def test_rules_detect_levels():
    hits = {h["rule"]: h["severity"] for h in check(F)}
    assert hits["aqi"] == "warning" and hits["heat"] == "warning"


def test_template_used_when_llm_fails(monkeypatch):
    monkeypatch.setattr(alert_mod, "call_llm", lambda *a, **k: (None, "template"))
    monkeypatch.setattr(alert_mod.hio, "log_rows", lambda *a, **k: None)
    out = alert_mod.alert_node({"forecast": F, "forecast_target_time": "x"})
    assert out["new_alert"] and all(r["source"] == "template" for r in out["new_alerts"])


def test_no_repeat_alert_at_same_severity(monkeypatch):
    monkeypatch.setattr(alert_mod, "call_llm", lambda *a, **k: (None, "template"))
    monkeypatch.setattr(alert_mod.hio, "log_rows", lambda *a, **k: None)
    first = alert_mod.alert_node({"forecast": F})
    again = alert_mod.alert_node({"forecast": F, "alert_levels": first["alert_levels"]})
    assert again["new_alert"] is False
