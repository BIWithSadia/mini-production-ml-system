"""Online fraud-scoring service.

Run:  uv run uvicorn serving.app:app --app-dir src --port 8000
Docs: http://127.0.0.1:8000/docs
"""
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.schemas import V_FIELDS, Health, Prediction, Transaction

ARTIFACTS = Path("artifacts")
FEATURES = V_FIELDS + ["Amount"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fraud-api")

STATE = {"model": None, "meta": {}, "ref": {}}
COUNTERS = {"requests": 0, "model_scored": 0, "fallback": 0, "flagged": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load artifacts ONCE at startup, never inside the request handler
    try:
        STATE["meta"] = json.loads((ARTIFACTS / "model_meta.json").read_text())
        STATE["ref"] = json.loads((ARTIFACTS / "reference_stats.json").read_text())
        STATE["model"] = joblib.load(ARTIFACTS / "model.joblib")
        log.info("Model %s loaded (threshold=%s)", STATE["meta"]["model_version"], STATE["meta"]["threshold"])
    except Exception as exc:  # service still starts, in degraded (fallback) mode
        log.error("Model load failed, running in fallback mode: %s", exc)
        STATE["model"] = None
    yield


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Default handler echoes the bad input back; NaN/inf can't be JSON-encoded -> 500.
    # Return field + message only, so any bad payload gets a clean 422.
    errors = [{"field": ".".join(str(p) for p in e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    log.warning("Rejected request: %s", errors)
    return JSONResponse(status_code=422, content={"detail": errors})

def input_warnings(row: dict) -> list:
    """Flag nulls and values outside the training range (scored anyway, but surfaced)."""
    warns = []
    ref = STATE["ref"].get("features", {})
    for col in FEATURES:
        val = row.get(col)
        if val is None:
            warns.append(f"{col}: missing, imputed with training median")
        elif col in ref and not (ref[col]["min"] <= val <= ref[col]["max"]):
            warns.append(f"{col}: {val} outside training range [{ref[col]['min']:.2f}, {ref[col]['max']:.2f}]")
    return warns


def fallback_decision(amount: float) -> bool:
    """Degraded mode: hold high-value transactions for manual review."""
    return amount >= STATE["ref"].get("fallback_amount_threshold", 1000.0)


@app.get("/health", response_model=Health)
def health():
    loaded = STATE["model"] is not None
    return Health(status="ok" if loaded else "degraded", model_loaded=loaded,
                  model_version=STATE["meta"].get("model_version", "unknown"),
                  threshold=STATE["meta"].get("threshold"))


@app.get("/metrics")
def metrics():
    return COUNTERS


@app.post("/predict", response_model=Prediction)
def predict(txn: Transaction):
    t0 = time.perf_counter()
    COUNTERS["requests"] += 1
    row = txn.model_dump()
    warns = input_warnings(row)
    version = STATE["meta"].get("model_version", "unknown")

    try:
        if STATE["model"] is None:
            raise RuntimeError("model not loaded")
        X = pd.DataFrame([[row[c] for c in FEATURES]], columns=FEATURES, dtype=float)
        proba = float(STATE["model"].predict_proba(X)[0, 1])
        thr = float(STATE["meta"]["threshold"])
        is_fraud, source = proba >= thr, "model"
        COUNTERS["model_scored"] += 1
    except Exception as exc:
        log.warning("Scoring failed for %s, using fallback: %s", txn.transaction_id, exc)
        proba, thr = None, None
        is_fraud, source = fallback_decision(txn.Amount), "fallback_rule"
        warns.append("model unavailable: fallback rule applied")
        COUNTERS["fallback"] += 1

    COUNTERS["flagged"] += int(is_fraud)
    latency = (time.perf_counter() - t0) * 1000
    log.info("txn=%s source=%s proba=%s flagged=%s latency_ms=%.2f",
             txn.transaction_id, source, proba, is_fraud, latency)
    return Prediction(transaction_id=txn.transaction_id, fraud_probability=proba, is_fraud=is_fraud,
                      threshold=thr, decision_source=source, model_version=version,
                      warnings=warns, latency_ms=round(latency, 3))