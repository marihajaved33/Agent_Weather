import json

import pandas as pd

from src.config import CFG
from src.store import hopsworks_io as hio

KEYS = ("alert_levels", "last_report_time", "last_drift_train_time")


def load_state():
    df = hio.read_or_empty(CFG["store"]["ledger_state"])
    if df.empty:
        return {}
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return json.loads(df.sort_values("ts").iloc[-1]["state_json"])


def save_state(state):
    keep = {k: state.get(k) for k in KEYS}
    hio.log_rows(CFG["store"]["ledger_state"], [{"state_json": json.dumps(keep)}])
