# mini-production-ml-system
# Mini Production ML System — Credit Card Fraud Detection

End-to-end ML system for real-time credit card fraud scoring: leak-free data pipeline, cost-aware model, FastAPI service with validation and fallback, latency benchmark, robustness tests and drift monitoring.

**Course:** ML Model Engineering — Graded Assignment 1 (Option B)
**Author:** Sadia Begum (2025EM1200265)

## Dataset
[Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions over 2 days, 0.17% fraud. Features V1–V28 are PCA-anonymised; plus `Amount`, `Time`, `Class`.
The raw file is not committed. Download `creditcard.csv` into `data/`.

## Project structure
```
src/
  data_pipeline.py     # validation, temporal 70/15/15 split, train-only dedup, leakage audit
  train.py             # LogReg baseline + LightGBM, class-weight ablation, cost-based threshold
  evaluate.py          # test-set metrics, PR curve, confusion matrix
  reference_stats.py   # training profile for serving warnings, fallback rule, drift baseline
  serving/
    schemas.py         # Pydantic request/response contracts
    app.py             # FastAPI: /health, /predict, /metrics
  benchmark.py         # p50/p95/p99 latency over 500 requests
  drift_monitor.py     # PSI/KS feature drift, score drift, label drift
tests/test_api.py      # 14 robustness tests
artifacts/             # model, metadata, reports, charts
docs/screenshots/      # API and test evidence
```

## How to run
```bash
uv venv && uv pip install -r requirements.txt

uv run python src/data_pipeline.py       # -> data/{train,val,test}.parquet
uv run python src/train.py               # -> artifacts/model.joblib, model_meta.json
uv run python src/evaluate.py            # -> artifacts/test_metrics.json, charts
uv run python src/reference_stats.py     # -> artifacts/reference_stats.json

# Terminal 1: start the API (docs at http://127.0.0.1:8000/docs)
uv run uvicorn serving.app:app --app-dir src --port 8000

# Terminal 2
uv run python src/benchmark.py           # latency p50/p95/p99
uv run pytest -v                         # robustness tests
uv run python src/drift_monitor.py       # drift report
```

## Key design decisions
- **Temporal split** (by `Time`, 70/15/15) to mimic production: train on the past, test on the future. `Time` is excluded from features; duplicates are removed from train only; a leakage audit checks ordering.
- **Single sklearn Pipeline** (impute → log1p/scale → model), fitted on train only and saved as one artifact, so serving applies identical preprocessing (no training-serving skew).
- **PR-AUC** as the main metric (accuracy is meaningless at 0.17% fraud).
- **Cost-based threshold**: a missed fraud costs its `Amount`; a false alarm costs $5 review. Threshold tuned on validation.
- **Fallback**: if the model fails, the API stays up and flags transactions above the training 99th-percentile amount ($1,031.93) for manual review.

## Results (test set — the latest 15% of time)
| Model | PR-AUC | Precision | Recall | F1 | Expected cost |
|---|---|---|---|---|---|
| No model | – | – | – | – | $6,168.88 |
| Logistic Regression (baseline) | 0.690 | 0.464 | 0.750 | 0.574 | $2,597.40 |
| **LightGBM** (thr 0.05) | **0.765** | 0.684 | 0.750 | 0.716 | **$2,462.40** |

LightGBM catches 39 of 52 frauds (75%) with 18 false alarms out of 42,669 legitimate transactions, cutting expected fraud cost by 60% versus no model.

## Serving performance (500 sequential requests, localhost, Windows laptop)
| | p50 | p95 | p99 |
|---|---|---|---|
| End-to-end (ms) | 31.78 | 51.14 | 91.78 |
| Server inference (ms) | 23.11 | 36.14 | 64.08 |

Throughput: about 29 requests/s from a single client.

## Robustness
14 pytest checks cover missing values (imputed and warned), out-of-range values (scored and warned), malformed payloads (negative/huge amount, wrong types, NaN, broken JSON, unknown fields → 422, never 500), and the model-down fallback. The tests caught and fixed a bug where NaN inputs caused a 500.

## Drift monitoring
| Batch | Max feature PSI | Score PSI | Action |
|---|---|---|---|
| Validation | 0.94 (V1) | 0.003 | Investigate |
| Test | 1.01 (V1) | 0.018 | Investigate |
| Test + injected drift | 5.24 (V14) | 0.929 | **Retrain review** |

Feature PSI alone fires on natural shifts, while the score distribution stays stable. So retraining is triggered by **score PSI > 0.25**; feature drift triggers investigation.