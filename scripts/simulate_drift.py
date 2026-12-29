import sys

import pandas as pd

from src.agents.drift import D, act, data_drift, model_drift
from src.config import CFG
from src.store import hopsworks_io as hio
from src.training import registry

ref, val_rmse = registry.load_reference()
feats = hio.read(CFG["store"]["features"])
feats["timestamp"] = pd.to_datetime(feats["timestamp"], utc=True)
live = feats.sort_values("timestamp").tail(D["window_hours"]).copy()
print("normal  PSI:", {k: round(v["psi"], 3) for k, v in data_drift(live, ref).items()})

shifted = live.copy()
shifted["temperature"] += 10
for c in ("pm2_5", "pm10"):
    shifted[c] *= 3
res = data_drift(shifted, ref)
print("shifted PSI:", {k: round(v["psi"], 3) for k, v in res.items()})

now = pd.Timestamp.now(tz="UTC").floor("h")
ts = pd.date_range(now - pd.Timedelta(hours=60), now - pd.Timedelta(hours=1), freq="h", tz="UTC")
raw = pd.DataFrame(
    {"timestamp": ts, **{c: 25.0 for c in ("aqi", "temperature", "precip", "humidity", "uv", "wind_speed")}}
)
ledger = pd.DataFrame({"metric": "temperature", "forecast": 40.0, "target_time": ts})  # deliberately bad forecasts
print("model drift:", model_drift(ledger, raw, val_rmse, now))

if "--act" in sys.argv:  # needs GH_DISPATCH_TOKEN in .env
    events = [
        {"drift_type": "data", "metric": k, "score": v["psi"], "threshold": D["psi_threshold"], "detail": "simulation"}
        for k, v in res.items()
        if v["psi"] >= D["psi_threshold"]
    ]
    print("first call :", act(events, {}, now))
    print("second call (cooldown):", act(events, {"last_drift_train_time": now.isoformat()}, now))
