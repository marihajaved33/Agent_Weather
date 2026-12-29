import logging
import uuid

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.agents import persist
from src.agents.alert import alert_node
from src.agents.drift import drift_node
from src.agents.forecast import forecast_node
from src.agents.llm import flush_calls
from src.agents.report import report_node
from src.agents.state import AgentState
from src.config import CFG

log = logging.getLogger("graph")


def safe(fn):
    """One failing agent must not stop the others."""

    def wrapped(state):
        try:
            return fn(state)
        except Exception:
            log.exception("node %s failed", fn.__name__)
            return {}

    wrapped.__name__ = fn.__name__
    return wrapped


def route(state):
    return "report" if (state.get("new_alert") or state.get("is_daily_run")) else "skip"


def build():
    g = StateGraph(AgentState)
    g.add_node("forecast", safe(forecast_node))
    g.add_node("alert", safe(alert_node))
    g.add_node("drift", safe(drift_node))
    g.add_node("report", safe(report_node))
    g.add_edge(START, "forecast")
    g.add_edge("forecast", "alert")
    g.add_edge("alert", "drift")
    g.add_conditional_edges("drift", route, {"report": "report", "skip": END})
    g.add_edge("report", END)
    return g.compile()


def main():
    now = pd.Timestamp.now(tz="UTC")
    state = persist.load_state()
    state.update(
        {
            "run_id": uuid.uuid4().hex[:8],
            "run_time": now.isoformat(),
            "is_daily_run": now.hour == CFG["report_hour_utc"] or not state.get("last_report_time"),
            "alerts": [],
            "new_alerts": [],
            "new_alert": False,
            "drift_events": [],
            "report": None,
        }
    )
    try:
        final = build().invoke(state)
        persist.save_state(final)
    finally:
        flush_calls()
    log.info("run %s finished", state["run_id"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
