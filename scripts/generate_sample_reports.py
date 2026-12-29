import csv
import json
import re

import pandas as pd

from src.agents.llm import call_llm
from src.agents.report import PROMPT, facts_for, numbers_ok, template_report
from src.config import ROOT

NUM = re.compile(r"[0-9]+(?:[.][0-9]+)?")
FACT_KEYS = ["aqi", "temperature_c", "rain_probability_percent", "humidity_percent", "uv_index", "wind_speed_kmh"]
KEYWORDS = {  # at least one of these must appear in the text for every active alert
    "aqi": ["mask", "indoor", "air quality", "outdoor", "limit", "pollution"],
    "heat": ["water", "hydrat", "shade", "cool", "midday"],
    "cold": ["warm", "layer", "cold", "frost"],
    "rain_chance": ["umbrella", "rain"],
    "heavy_rain": ["flood", "umbrella", "avoid", "rain"],
    "dry_air": ["water", "hydrat", "moistur", "dry"],
    "uv": ["sunscreen", "hat", "shade", "uv", "sun"],
    "wind": ["secure", "wind", "gust", "loose"],
    "humid_heat": ["water", "rest", "cool", "humid", "shade"],
}
JUDGE = """You are a strict reviewer of weather reports.
Facts: {facts}
Report: {report}
Return ONLY JSON with the keys readable (1 or 0), useful (1 or 0) and comment (short string).
readable = clear, correct English, news-like tone. useful = the advice fits the hazards in the facts."""


def sc(aqi, temp, precip, rain, hum, uv, wind, wdir, alerts=()):
    return {
        "forecast": {
            "aqi": aqi,
            "temperature": temp,
            "precip": precip,
            "rain_prob": rain,
            "humidity": hum,
            "uv": uv,
            "wind_speed": wind,
            "wind_dir": wdir,
        },
        "forecast_target_time": "2026-12-26T06:00:00+00:00",
        "alerts": [{"severity": s, "rule": r} for s, r in alerts],
    }


SCENARIOS = {
    "calm day": sc(60, 22.5, 0.0, 0.05, 55, 4, 12, 270),
    "severe smog": sc(230, 12, 0.0, 0.02, 70, 2, 5, 45, [("severe", "aqi")]),
    "heatwave": sc(130, 43, 0.0, 0.0, 25, 10, 18, 200, [("warning", "heat"), ("warning", "uv")]),
    "heavy rain": sc(40, 18, 9.5, 0.9, 92, 1, 30, 150, [("warning", "heavy_rain"), ("advisory", "rain_chance")]),
    "strong wind": sc(55, 15, 0.2, 0.3, 60, 3, 65, 300, [("warning", "wind")]),
    "freezing": sc(80, -1, 0.0, 0.1, 65, 1, 10, 0, [("warning", "cold")]),
    "humid heat": sc(110, 36, 0.5, 0.4, 92, 7, 8, 120, [("warning", "humid_heat"), ("advisory", "uv")]),
    "very dry": sc(95, 28, 0.0, 0.0, 15, 8, 20, 250, [("advisory", "dry_air"), ("warning", "uv")]),
    "mixed hazards": sc(
        160, 30, 2.0, 0.6, 70, 6, 42, 90, [("warning", "aqi"), ("advisory", "wind"), ("advisory", "uv")]
    ),
    "mild night": sc(45, 16, 0.0, 0.05, 80, 0, 6, 180),
}


def generate(state):
    facts = facts_for(state)
    text, _ = call_llm(PROMPT.format(facts=json.dumps(facts)), "report", json_mode=True)
    if text:
        try:
            d = json.loads(text)
            if (
                all(k in d for k in ("headline", "summary", "details", "advice"))
                and isinstance(d["details"], list)
                and numbers_ok(text, facts)
            ):
                return facts, d, "llm"
        except Exception:
            pass
    return facts, template_report(facts), "template"


def all_text(r):
    return " ".join([str(r["headline"]), str(r["summary"]), " ".join(map(str, r["details"])), str(r["advice"])])


def coverage(r, facts):
    found = [float(x) for x in NUM.findall(all_text(r))]
    hit = sum(any(abs(f - float(facts[k])) <= 0.51 for f in found) for k in FACT_KEYS)
    return hit / len(FACT_KEYS)


def rule_numbers(r, facts):
    cov = coverage(r, facts)
    ok = numbers_ok(all_text(r), facts) and cov >= 0.8
    return ok, ([] if ok else [f"numbers: coverage {cov:.2f} or a number not in the facts"])


def rule_readable(r):
    problems = []
    text = all_text(r)
    words = len(text.split())
    sentences = len([s for s in re.split(r"[.!?]+", str(r["summary"])) if s.strip()])
    if not 3 <= len(str(r["headline"]).split()) <= 18:
        problems.append("headline length")
    if not 1 <= sentences <= 5:
        problems.append("summary sentence count")
    if len(r["details"]) < 5 or any(not str(d).strip() for d in r["details"]):
        problems.append("details incomplete")
    if not 40 <= words <= 250:
        problems.append("overall length")
    if any(p in text.lower() for p in ("n/a", "null", "nan", "undefined", "{", "}")):
        problems.append("placeholder text")
    return not problems, problems


def rule_useful(r, state):
    text = all_text(r).lower()
    missing = [a["rule"] for a in state["alerts"] if not any(k in text for k in KEYWORDS.get(a["rule"], []))]
    if missing:
        return False, ["no advice for " + ", ".join(missing)]
    if len(str(r["advice"]).split()) < 5:
        return False, ["advice too short"]
    return True, []


def llm_review(r, facts):
    text, _ = call_llm(JUDGE.format(facts=json.dumps(facts), report=json.dumps(r)), "judge", json_mode=True)
    try:
        d = json.loads(text)
        return int(d.get("readable")), int(d.get("useful")), str(d.get("comment", ""))[:100]
    except Exception:
        return None, None, "LLM reviewer unavailable"


def main():
    rows, md = [], ["# Sample weather reports and automatic ratings", ""]
    for name, state in SCENARIOS.items():
        facts, report, source = generate(state)
        n_ok, n_p = rule_numbers(report, facts)
        r_ok, r_p = rule_readable(report)
        u_ok, u_p = rule_useful(report, state)
        lr, lu, lc = llm_review(report, facts)
        readable = int(r_ok and lr != 0)
        useful = int(u_ok and lu != 0)
        comment = "; ".join(n_p + r_p + u_p + ([lc] if lc else []))
        rows.append(
            {
                "scenario": name,
                "source": source,
                "headline": report["headline"],
                "coverage": round(coverage(report, facts), 2),
                "numbers_correct": int(n_ok),
                "readable": readable,
                "useful": useful,
                "comment": comment,
                "rated_by": "automatic: rule checks + LLM reviewer",
            }
        )
        md += [
            f"## {name} (source: {source})",
            f"Facts: {json.dumps(facts)}",
            "",
            f"**{report['headline']}**",
            "",
            str(report["summary"]),
            "",
        ]
        md += [f"- {d}" for d in report["details"]]
        md += [
            "",
            f"Advice: {report['advice']}",
            "",
            f"Ratings: numbers {int(n_ok)}, readable {readable}, useful {useful}. {comment}",
            "",
        ]
        print(f"{name:15s} source={source:8s} numbers={int(n_ok)} readable={readable} useful={useful}  {comment}")

    out = ROOT / "docs"
    with open(out / "report_ratings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "sample_reports.md").write_text("\n".join(md), encoding="utf-8")

    df = pd.DataFrame(rows)
    print()
    print("Share of reports passing (out of %d):" % len(df))
    print(df[["numbers_correct", "readable", "useful"]].mean().round(2).to_string())
    print("written by: " + df["source"].value_counts().to_string().replace(chr(10), ", "))
    print("saved docs/report_ratings.csv and docs/sample_reports.md")


if __name__ == "__main__":
    main()
