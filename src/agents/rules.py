import yaml

from src.config import ROOT

with open(ROOT / "config" / "alert_rules.yaml", encoding="utf-8") as f:
    RULES = yaml.safe_load(f)
ORDER = {"advisory": 1, "warning": 2, "severe": 3}


def check(forecast):
    """Pure function: forecast dict in, list of triggered hazards (highest level reached) out."""
    hits = []
    for r in RULES["rules"]:
        v = forecast.get(r["metric"])
        if v is None or v != v:
            continue
        sev = None
        for lvl, th in sorted(r["levels"].items(), key=lambda kv: ORDER[kv[0]]):
            if (v >= th) if r["direction"] == "above" else (v <= th):
                sev = lvl
        if sev:
            hits.append(
                {
                    "rule": r["id"],
                    "metric": r["metric"],
                    "direction": r["direction"],
                    "severity": sev,
                    "value": round(float(v), 2),
                    "threshold": float(r["levels"][sev]),
                }
            )
    t, h = forecast.get("temperature"), forecast.get("humidity")
    if t is not None and h is not None:
        sev = None
        for lvl, (hum_th, temp_th) in sorted(RULES["humid_heat"].items(), key=lambda kv: ORDER[kv[0]]):
            if h >= hum_th and t >= temp_th:
                sev = lvl
        if sev:
            hits.append(
                {
                    "rule": "humid_heat",
                    "metric": "humidity",
                    "direction": "above",
                    "severity": sev,
                    "value": round(float(h), 2),
                    "threshold": float(RULES["humid_heat"][sev][0]),
                }
            )
    return hits
