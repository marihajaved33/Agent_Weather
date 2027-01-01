import json
import logging
import tempfile
import time
from pathlib import Path

import joblib
import pandas as pd

from src.store import hopsworks_io as hio
from src.training.metrics import scores
from src.training.models import predict

log = logging.getLogger(__name__)


def _mr():
    return hio.project().get_model_registry()


def latest(name):
    try:
        models = _mr().get_models(name)
        return max(models, key=lambda m: m.version) if models else None
    except Exception as e:
        log.info("no model named %s yet (%s)", name, e)
        return None


def load(name, tries=3):
    m = latest(name)
    if m is None:
        raise RuntimeError(f"model {name} not found in registry")
    last = None
    for attempt in range(tries):
        try:
            d = Path(m.download() if attempt == 0 else m.download(local_path=tempfile.mkdtemp()))
            return joblib.load(d / "model.joblib"), json.loads((d / "meta.json").read_text()), m.version
        except Exception as e:
            last = e
            log.warning("download of %s failed (%s), retry %d/%d", name, e, attempt + 1, tries)
            time.sleep(5 * (attempt + 1))
    raise last


def save(name, model, meta, metrics):
    d = Path(tempfile.mkdtemp())
    joblib.dump(model, d / "model.joblib", compress=3)
    (d / "meta.json").write_text(json.dumps(meta))
    m = _mr().python.create_model(name=name, metrics=metrics, description=meta.get("description", name))
    m.save(str(d))
    return m


def maybe_promote(target, family, model, feats, val, kind, margin=0.01, trigger="daily", force=False):
    """Returns (log_record, reference_rmse). Promotes only if clearly better on the same validation window."""
    name = f"aw_{target}"
    y = val[f"target_{target}"]
    new_rmse = scores(y, predict(model, val[feats], kind), kind)["rmse"]
    cur_rmse, decision = float("nan"), "promoted (first model)"
    if latest(name) is not None:
        old, meta, ver = load(name)
        cur_rmse = scores(y, predict(old, val[meta["features"]], meta["kind"]), meta["kind"])["rmse"]
        decision = f"promoted (replaced v{ver})" if new_rmse < cur_rmse * (1 - margin) else f"kept current v{ver}"
    if force and not decision.startswith('promoted'):
        decision = 'promoted (forced full retrain; ' + decision + ')'
    promoted = decision.startswith("promoted")
    if promoted:
        save(name, model, {"features": feats, "kind": kind, "family": family, "val_rmse": new_rmse}, {"rmse": new_rmse})
    record = {
        "metric": target,
        "candidate": family,
        "new_val_rmse": new_rmse,
        "current_val_rmse": cur_rmse,
        "decision": decision,
        "trigger_type": trigger,
    }
    return record, (new_rmse if promoted else cur_rmse)


def save_reference(train, feats, val_rmse):
    """Training feature sample and usual validation errors, used by the Drift Agent."""
    sample = train[feats].sample(min(2000, len(train)), random_state=0)
    d = Path(tempfile.mkdtemp())
    sample.to_parquet(d / "ref_sample.parquet")
    (d / "val_rmse.json").write_text(json.dumps(val_rmse))
    m = _mr().python.create_model(
        name="aw_reference",
        metrics={"n_rows": float(len(sample))},
        description="training reference for drift detection",
    )
    m.save(str(d))


def load_reference():
    m = latest("aw_reference")
    d = Path(m.download())
    return pd.read_parquet(d / "ref_sample.parquet"), json.loads((d / "val_rmse.json").read_text())
