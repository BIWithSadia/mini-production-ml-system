"""Pydantic request/response contracts for the fraud scoring API."""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

V_FIELDS = [f"V{i}" for i in range(1, 29)]

# Request: V1..V28 may be null (imputed by the fitted pipeline); Amount is required and >= 0.
# NaN/inf are rejected, unknown fields are rejected.
_fields = {v: (Optional[float], Field(default=None, description="Anonymised PCA feature")) for v in V_FIELDS}
_fields["transaction_id"] = (str, Field(..., min_length=1, max_length=64))
_fields["Amount"] = (float, Field(..., ge=0, le=1_000_000, description="Transaction amount"))

Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    **_fields,
)


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: Optional[float] = None
    is_fraud: bool
    threshold: Optional[float] = None
    decision_source: Literal["model", "fallback_rule"]
    model_version: str
    warnings: List[str] = []
    latency_ms: float


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
    threshold: Optional[float] = None