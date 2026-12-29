import logging
import time

import pandas as pd
from groq import Groq

from src.config import CFG, env
from src.store import hopsworks_io as hio

log = logging.getLogger(__name__)
CALLS = []
_client = None


def client():
    global _client
    if _client is None:
        _client = Groq(api_key=env("GROQ_API_KEY"), timeout=30.0, max_retries=0)
    return _client


def _record(agent, model, prompt, response, t0, status, error=""):
    CALLS.append(
        {
            "agent": agent,
            "model_name": model,
            "prompt": prompt[:4000],
            "response": (response or "")[:4000],
            "latency_ms": int((time.time() - t0) * 1000),
            "status": status,
            "error": error[:300],
            "ts": pd.Timestamp.now(tz="UTC"),
        }
    )


def call_llm(prompt, agent, system="You are a careful assistant.", json_mode=False, tries=2):
    """Returns (text, model). text is None when every model failed."""
    for model in (CFG["llm"]["primary"], CFG["llm"]["secondary"]):
        for attempt in range(tries):
            t0 = time.time()
            try:
                extra = {"response_format": {"type": "json_object"}} if json_mode else {}
                r = client().chat.completions.create(
                    model=model,
                    temperature=0.3,
                    max_tokens=700,
                    **extra,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                )
                text = r.choices[0].message.content
                _record(agent, model, prompt, text, t0, "success")
                return text, model
            except Exception as e:
                _record(agent, model, prompt, "", t0, "failed", str(e))
                log.warning("LLM call failed (%s, attempt %d): %s", model, attempt + 1, e)
                time.sleep(2**attempt)
    _record(agent, "template", prompt, "", time.time(), "fallback", "all LLM calls failed; template used")
    return None, "template"


def flush_calls():
    global CALLS
    rows, CALLS = CALLS, []
    hio.log_rows(CFG["store"]["call_log"], rows)
