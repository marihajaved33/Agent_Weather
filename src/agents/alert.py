import json
import logging

from src.agents.llm import call_llm
from src.agents.rules import ORDER, check
from src.config import CFG
from src.store import hopsworks_io as hio

log = logging.getLogger(__name__)

ADVICE = {  # (general public, sensitive groups, outdoor workers)
    "aqi": (
        "limit strenuous outdoor activity",
        "stay indoors and keep medication close",
        "wear an N95 mask and rest indoors often",
    ),
    "heat": (
        "drink water and avoid the midday sun",
        "stay in cool rooms and check on others",
        "move heavy work to cooler hours and rest often",
    ),
    "cold": ("dress in layers", "keep warm and avoid long exposure", "take warm breaks and protect hands and feet"),
    "rain_chance": ("carry an umbrella", "plan indoor alternatives", "prepare rain gear and protect equipment"),
    "heavy_rain": ("avoid flooded roads", "stay home if possible", "pause outdoor work near drains and low ground"),
    "dry_air": (
        "drink water and use moisturiser",
        "use a humidifier if you have breathing problems",
        "drink water regularly",
    ),
    "uv": ("use sunscreen and a hat", "avoid direct sun at midday", "cover up and use shade breaks"),
    "wind": ("secure loose objects", "avoid exposed places", "stop work at height and secure materials"),
    "humid_heat": ("rest in shade and drink water", "stay in cool rooms", "reduce workload and rest often"),
}
PROMPT = """Write short public weather alerts as JSON for three audiences.
Facts (use only these numbers): {facts}
Return ONLY a JSON object with the keys general_public, sensitive_groups and outdoor_workers.
Each value is at most two calm, practical sentences."""
KEYS = ("general_public", "sensitive_groups", "outdoor_workers")


def template_messages(h):
    rule, sev, val, th = h["rule"], h["severity"], h["value"], h["threshold"]
    name = rule.replace("_", " ")
    base = f"{sev.capitalize()} {name} alert: forecast {val} against threshold {th}."
    g, s, w = ADVICE[rule]
    return {
        "general_public": f"{base} Please {g}.",
        "sensitive_groups": f"{base} Please {s}.",
        "outdoor_workers": f"{base} Please {w}.",
    }


def parse_messages(text):
    d = json.loads(text)
    if all(isinstance(d.get(k), str) and d[k].strip() for k in KEYS):
        return {k: d[k].strip() for k in KEYS}
    raise ValueError("JSON is missing a required key")


def alert_node(state):
    forecast = state.get("forecast")
    if not forecast:
        return {}
    hits = check(forecast)
    prev = state.get("alert_levels") or {}
    levels = {h["rule"]: h["severity"] for h in hits}
    new_hits = [h for h in hits if ORDER[h["severity"]] > ORDER.get(prev.get(h["rule"]), 0)]
    rows = []
    for h in new_hits:
        text, _ = call_llm(PROMPT.format(facts=json.dumps(h)), "alert", json_mode=True)
        msgs, source = None, "template"
        if text:
            try:
                msgs, source = parse_messages(text), "llm"
            except Exception as e:
                log.warning("alert JSON rejected: %s", e)
        rows.append(
            {
                **h,
                "target_time": state.get("forecast_target_time", ""),
                "source": source,
                **(msgs or template_messages(h)),
            }
        )
    hio.log_rows(CFG["store"]["alerts"], rows)
    return {"alerts": hits, "alert_levels": levels, "new_alert": bool(new_hits), "new_alerts": rows}
