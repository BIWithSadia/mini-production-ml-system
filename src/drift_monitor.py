"""Drift monitor: compares a batch of production-like data against the training reference.

- PSI per feature (and on model scores) using the training decile bins from reference_stats.json
- KS two-sample test per feature against the training data
- Fraud-rate change (label drift; in production labels arrive late via chargebacks)

Batches checked:
  val, test       -> real later time windows (natural drift)
  test_simulated  -> test with injected drift (Amount x2, V14 shifted) to prove alerts fire

Run:  uv run python src/drift_monitor.py
Out:  artifacts/drift_report.json, artifacts/drift_psi.png
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from data_pipeline import FEATURES, TARGET

ARTIFACTS = Path("artifacts")
PSI_WARN, PSI_ALERT = 0.10, 0.25   # <0.1 stable, 0.1-0.25 moderate, >0.25 significant
KS_ALERT = 0.10                     # KS statistic; p-values alone are too sensitive at this sample size
EPS = 1e-6


def psi(expected_pct, actual_values, edges):
    bins = np.concatenate([[-np.inf], edges, [np.inf]])
    actual = np.histogram(actual_values, bins=bins)[0] / len(actual_values)
    e, a = np.clip(np.array(expected_pct), EPS, None), np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(p):
    return "ALERT" if p > PSI_ALERT else "WARN" if p > PSI_WARN else "OK"


def check_batch(name, batch, train, ref, model):
    feats = {}
    for col in FEATURES:
        r = ref["features"][col]
        p = psi(r["psi_expected_pct"], batch[col], np.array(r["psi_edges"]))
        ks = ks_2samp(train[col], batch[col])
        feats[col] = {"psi": round(p, 4), "ks_stat": round(float(ks.statistic), 4),
                      "ks_p": float(ks.pvalue), "status": status(p)}

    scores = model.predict_proba(batch[FEATURES])[:, 1]
    score_psi = psi(ref["score"]["psi_expected_pct"], scores, np.array(ref["score"]["psi_edges"]))

    alerts = [c for c, v in feats.items() if v["status"] == "ALERT" or v["ks_stat"] > KS_ALERT]
    warns = [c for c, v in feats.items() if v["status"] == "WARN" and c not in alerts]
    fraud_rate = float(batch[TARGET].mean())
    # Feature drift alone -> investigate (can be seasonality, e.g. time-of-day mix).
    # Drift in the model's OUTPUT distribution -> the model is actually affected -> retrain review.
    if score_psi > PSI_ALERT:
        action = "TRIGGER RETRAIN REVIEW"
    elif alerts or score_psi > PSI_WARN:
        action = "INVESTIGATE"
    else:
        action = "NONE"

    return {
        "batch": name, "n_rows": len(batch),
        "features_alert": alerts, "features_warn": warns,
        "max_psi": max((v["psi"], c) for c, v in feats.items()),
        "score_psi": round(score_psi, 4), "score_status": status(score_psi),
        "fraud_rate": round(fraud_rate, 5),
        "fraud_rate_change_vs_train": round(fraud_rate / ref["fraud_rate"] - 1, 3),
        "action": action,
        "features": feats,
    }


def main():
    ref = json.loads((ARTIFACTS / "reference_stats.json").read_text())
    model = joblib.load(ARTIFACTS / "model.joblib")
    train = pd.read_parquet("data/train.parquet")
    val = pd.read_parquet("data/val.parquet")
    test = pd.read_parquet("data/test.parquet")

    drifted = test.copy()
    drifted["Amount"] = drifted["Amount"] * 2          # e.g. inflation / new merchant mix
    drifted["V14"] = drifted["V14"] - 2.0              # upstream change in a key fraud feature

    reports = [check_batch(n, b, train, ref, model)
               for n, b in [("val", val), ("test", test), ("test_simulated_drift", drifted)]]
    (ARTIFACTS / "drift_report.json").write_text(json.dumps(reports, indent=2))

    # Chart: PSI per feature for each batch
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(FEATURES)); w = 0.28
    for i, rep in enumerate(reports):
        ax.bar(x + (i - 1) * w, [rep["features"][c]["psi"] for c in FEATURES], w, label=rep["batch"])
    ax.axhline(PSI_WARN, color="orange", ls="--", lw=1, label="PSI 0.10 (warn)")
    ax.axhline(PSI_ALERT, color="red", ls="--", lw=1, label="PSI 0.25 (alert)")
    ax.set_xticks(x); ax.set_xticklabels(FEATURES, rotation=90)
    ax.set_ylabel("PSI vs training"); ax.set_title("Feature drift (PSI) by batch"); ax.legend()
    plt.tight_layout(); plt.savefig(ARTIFACTS / "drift_psi.png", dpi=150)

    for r in reports:
        print(f"\n[{r['batch']}] rows={r['n_rows']}  action={r['action']}")
        print(f"  max feature PSI = {r['max_psi'][0]:.4f} ({r['max_psi'][1]})")
        print(f"  score PSI = {r['score_psi']} ({r['score_status']})")
        print(f"  fraud rate = {r['fraud_rate']:.4%}  ({r['fraud_rate_change_vs_train']:+.0%} vs train)")
        print(f"  alerts: {r['features_alert'] or '-'}   warns: {r['features_warn'] or '-'}")


if __name__ == "__main__":
    main()