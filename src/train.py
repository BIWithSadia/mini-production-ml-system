"""Phase 2 - baseline + main model training, threshold tuning, artifact export.

Run:  uv run python src/train.py
Needs: data/train.parquet, data/val.parquet  (from src/data_pipeline.py)
Out:  artifacts/model.joblib, artifacts/baseline.joblib, artifacts/model_meta.json
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from data_pipeline import FEATURES, TARGET

ARTIFACTS = Path("artifacts")
SEED = 42

# Business cost assumptions (documented in the report)
FP_COST = 5.0  # analyst review cost per false alarm ($)
# FN cost = the transaction Amount that is lost to fraud


def build_preprocessor() -> ColumnTransformer:
    """Fitted on train only (inside the Pipeline), then reused for val/test/inference."""
    v_cols = [c for c in FEATURES if c != "Amount"]
    amount_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    v_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("amount", amount_pipe, ["Amount"]), ("v", v_pipe, v_cols)])


def build_baseline() -> Pipeline:
    # Interpretable baseline: class-weighted logistic regression
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)),
    ])


def build_model(pos_weight: float) -> Pipeline:
    # Imbalance: weighted loss (scale_pos_weight, chosen by ablation) + cost-tuned threshold; no oversampling
    clf = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=pos_weight,
        random_state=SEED,
        verbose=-1,
    )
    return Pipeline([("prep", build_preprocessor()), ("clf", clf)])


def expected_cost(y, proba, amount, thr) -> float:
    pred = proba >= thr
    fn_cost = amount[(y == 1) & ~pred].sum()
    fp_cost = FP_COST * ((y == 0) & pred).sum()
    return float(fn_cost + fp_cost)


def tune_threshold(y, proba, amount) -> float:
    """Pick the threshold that minimises expected business cost on the validation set."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    costs = [expected_cost(y, proba, amount, t) for t in grid]
    return float(grid[int(np.argmin(costs))])


def summarise(y, proba, amount, thr) -> dict:
    pred = (proba >= thr).astype(int)
    return {
        "pr_auc": round(average_precision_score(y, proba), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "flagged": int(pred.sum()),
        "expected_cost": round(expected_cost(y, proba, amount, thr), 2),
    }


def main():
    train = pd.read_parquet("data/train.parquet")
    val = pd.read_parquet("data/val.parquet")
    X_tr, y_tr = train[FEATURES], train[TARGET].values
    X_va, y_va = val[FEATURES], val[TARGET].values
    amt_va = val["Amount"].values

    # Class-weight ablation: choose scale_pos_weight by validation PR-AUC
    full_ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())
    weight_grid = [1.0, 5.0, 25.0, 100.0, round(full_ratio, 1)]
    ablation = {}
    for w in weight_grid:
        p = build_model(w).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
        ablation[str(w)] = round(average_precision_score(y_va, p), 4)
    pos_weight = float(max(weight_grid, key=lambda w: ablation[str(w)]))
    print("scale_pos_weight ablation (val PR-AUC):", ablation, "-> chosen", pos_weight)

    results = {"class_weight_ablation_val_pr_auc": ablation}

    for name, pipe in [("baseline_logreg", build_baseline()), ("lightgbm", build_model(pos_weight))]:
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        proba = pipe.predict_proba(X_va)[:, 1]
        thr = tune_threshold(y_va, proba, amt_va)
        results[name] = {
            "fit_seconds": round(fit_s, 2),
            "threshold": thr,
            "val_at_0.5": summarise(y_va, proba, amt_va, 0.5),
            "val_at_tuned": summarise(y_va, proba, amt_va, thr),
        }
        joblib.dump(pipe, ARTIFACTS / ("baseline.joblib" if name.startswith("baseline") else "model.joblib"))

    # "Do nothing" reference: never flag anything
    results["no_model_reference"] = {"val_expected_cost": round(float(amt_va[y_va == 1].sum()), 2)}

    meta = {
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURES,
        "threshold": results["lightgbm"]["threshold"],
        "scale_pos_weight": round(pos_weight, 2),
        "fp_cost_assumption": FP_COST,
        "train_rows": len(train),
        "train_fraud_rate": round(float(y_tr.mean()), 5),
        "results": results,
    }
    (ARTIFACTS / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()