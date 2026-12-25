from typing import Optional, TypedDict


class AgentState(TypedDict, total=False):
    run_id: str
    run_time: str
    is_daily_run: bool
    forecast: dict
    forecast_target_time: str
    alerts: list
    new_alerts: list
    alert_levels: dict
    new_alert: bool
    drift_events: list
    last_drift_train_time: str
    report: Optional[dict]
    last_report_time: str