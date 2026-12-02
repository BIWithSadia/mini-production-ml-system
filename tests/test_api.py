"""Robustness tests for the fraud API: valid scoring, missing values, outliers,
malformed payloads, and the model-down fallback.

Run:  uv run pytest -v
"""
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from serving import app as app_module  # noqa: E402
from serving.app import app  # noqa: E402

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs startup, so the model is loaded
        yield c


@pytest.fixture(scope="module")
def rows():
    test = pd.read_parquet("data/test.parquet")
    return test[test.Class == 1].iloc[0], test[test.Class == 0].iloc[0]


def payload(row, tid="t1"):
    return {"transaction_id": tid, **{c: float(row[c]) for c in FEATURES}}


# ---------- happy path ----------
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_fraud_flagged_legit_passed(client, rows):
    fraud, legit = rows
    f = client.post("/predict", json=payload(fraud)).json()
    l = client.post("/predict", json=payload(legit)).json()
    assert f["is_fraud"] is True and f["decision_source"] == "model"
    assert l["is_fraud"] is False
    assert 0.0 <= l["fraud_probability"] <= 1.0


# ---------- missing values: imputed + warned, not rejected ----------
def test_missing_features_imputed_with_warning(client, rows):
    p = payload(rows[1])
    p["V3"] = None
    del p["V7"]
    r = client.post("/predict", json=p)
    assert r.status_code == 200
    w = " ".join(r.json()["warnings"])
    assert "V3: missing" in w and "V7: missing" in w


# ---------- outliers: scored but warned ----------
def test_out_of_range_value_warned(client, rows):
    p = payload(rows[1])
    p["V5"] = 999.0
    r = client.post("/predict", json=p)
    assert r.status_code == 200
    assert any("V5" in w and "outside training range" in w for w in r.json()["warnings"])


# ---------- malformed payloads: clean 422, never a 500 ----------
@pytest.mark.parametrize("field,value", [
    ("Amount", -5),           # negative amount
    ("Amount", "abc"),        # wrong type
    ("Amount", 5_000_000),    # above sane upper bound
    ("V1", "not-a-number"),   # wrong type on a feature
])
def test_bad_values_rejected(client, rows, field, value):
    p = payload(rows[1])
    p[field] = value
    assert client.post("/predict", json=p).status_code == 422


def test_missing_amount_rejected(client, rows):
    p = payload(rows[1]); del p["Amount"]
    assert client.post("/predict", json=p).status_code == 422


def test_missing_transaction_id_rejected(client, rows):
    p = payload(rows[1]); del p["transaction_id"]
    assert client.post("/predict", json=p).status_code == 422


def test_unknown_field_rejected(client, rows):
    p = payload(rows[1]); p["Time"] = 12345  # Time is deliberately not a feature
    assert client.post("/predict", json=p).status_code == 422


def test_nan_rejected(client, rows):
    body = '{"transaction_id": "n1", "Amount": NaN}'
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_broken_json_rejected(client):
    r = client.post("/predict", content='{"Amount": 10', headers={"Content-Type": "application/json"})
    assert r.status_code == 422


# ---------- fallback: model down -> rule, service stays up ----------
def test_fallback_when_model_down(client, rows):
    saved = app_module.STATE["model"]
    app_module.STATE["model"] = None
    try:
        assert client.get("/health").json()["status"] == "degraded"
        thr = app_module.STATE["ref"]["fallback_amount_threshold"]

        big = payload(rows[1], "big"); big["Amount"] = thr + 100
        small = payload(rows[1], "small"); small["Amount"] = 5.0
        rb = client.post("/predict", json=big).json()
        rs = client.post("/predict", json=small).json()

        assert rb["decision_source"] == "fallback_rule" and rb["is_fraud"] is True
        assert rs["decision_source"] == "fallback_rule" and rs["is_fraud"] is False
        assert rb["fraud_probability"] is None
    finally:
        app_module.STATE["model"] = saved