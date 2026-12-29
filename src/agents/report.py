import json
import logging
import re

import pandas as pd

from src.agents.llm import call_llm
from src.config import CFG
from src.store import hopsworks_io as hio

log = logging.getLogger(__name__)
NUM = re.compile(r"[0-9]+(?:[.][0-9]+)?")
IGNORE = {1, 2, 3, 24}
PROMPT = """You are a weather news writer. Write a short report on the forecast for the next 24 hours.
Use ONLY the numbers in these facts. Do not invent any value.
Facts: {facts}
Return ONLY JSON with the keys headline (string), summary (string, 2-3 sentences),
details (list of 6 short strings, one per metric) and advice (string, 1-2 sentences)."""


def facts_for(state):
    f = state["forecast"]
    return {
        "city": CFG["city"]["name"],
        "valid_for": state.get("forecast_target_time", ""),
        "aqi": round(f["aqi"]),
        "temperature_c": round(f["temperature"], 1),
        "rain_probability_percent": round(f["rain_prob"] * 100),
        "precip_mm_per_hour": round(f["precip"], 1),
        "humidity_percent": round(f["humidity"]),
        "uv_index": round(f["uv"], 1),
        "wind_speed_kmh": round(f["wind_speed"]),
        "wind_direction_deg": round(f["wind_dir"]),
        "active_alerts": [a["severity"] + " " + a["rule"] for a in state.get("alerts", [])],
    }


def numbers_ok(text, facts):
    allowed = []
    for v in facts.values():
        allowed += [float(x) for x in NUM.findall(str(v))]
    for x in NUM.findall(text):
        n = float(x)
        if n in IGNORE:
            continue
        if not any(abs(n - a) <= 0.51 for a in allowed):
            return False
    return True


def template_report(facts):
    alerts = ", ".join(facts["active_alerts"]) or "none"
    return {
        "headline": f"{facts['city']}: {facts['temperature_c']} C and AQI {facts['aqi']} expected tomorrow",
        "summary": (
            f"Expect {facts['temperature_c']} C with {facts['humidity_percent']}% humidity. "
            f"Chance of rain is {facts['rain_probability_percent']}%. Active alerts: {alerts}."
        ),
        "details": [
            f"Air quality index {facts['aqi']}",
            f"Temperature {facts['temperature_c']} C",
            f"Rain {facts['precip_mm_per_hour']} mm per hour, {facts['rain_probability_percent']}% chance",
            f"Humidity {facts['humidity_percent']}%",
            f"UV index {facts['uv_index']}",
            f"Wind {facts['wind_speed_kmh']} km/h from {facts['wind_direction_deg']} degrees",
        ],
        "advice": "Check the active alerts and plan outdoor activity accordingly.",
    }


def report_node(state):
    if not state.get("forecast"):
        return {}
    facts = facts_for(state)
    text, _ = call_llm(PROMPT.format(facts=json.dumps(facts)), "report", json_mode=True)
    report, source = None, "template"
    if text:
        try:
            d = json.loads(text)
            if not all(k in d for k in ("headline", "summary", "details", "advice")) or not isinstance(
                d["details"], list
            ):
                raise ValueError("missing keys")
            if numbers_ok(text, facts):
                report, source = d, "llm"
            else:
                log.warning("report numbers do not match the forecast; using template")
        except Exception as e:
            log.warning("report JSON rejected: %s", e)
    report = report or template_report(facts)
    row = {
        "headline": str(report["headline"]),
        "summary": str(report["summary"]),
        "details": " | ".join(str(x) for x in report["details"]),
        "advice": str(report["advice"]),
        "source": source,
        "trigger_type": "new_alert" if state.get("new_alert") else "daily",
    }
    hio.log_rows(CFG["store"]["reports"], [row])
    return {"report": row, "last_report_time": pd.Timestamp.now(tz="UTC").isoformat()}
