"""Phase 2 - final evaluation on the untouched test set.

Run:  uv run python src/evaluate.py
Needs: data/test.parquet, artifacts/model.joblib, artifacts/baseline.joblib, artifacts/model_meta.json
Out:  artifacts/test_metrics.json, artifacts/pr_curve.png, artifacts/confusion_matrix.png
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve

from data_pipeline import FEATURES, TARGET
from train import summarise

ARTIFACTS = Path("artifacts")


def main():
    meta = json.loads((ARTIFACTS / "model_meta.json").read_text())
    test = pd.read_parquet("data/test.parquet")
    X, y, amt = test[FEATURES], test[TARGET].values, test["Amount"].values

    models = {
        "baseline_logreg": (joblib.load(ARTIFACTS / "baseline.joblib"),
                            meta["results"]["baseline_logreg"]["threshold"]),
        "lightgbm": (joblib.load(ARTIFACTS / "model.joblib"), meta["threshold"]),
    }

    out = {"test_rows": len(test), "test_fraud": int(y.sum()),
           "no_model_expected_cost": round(float(amt[y == 1].sum()), 2)}
    plt.figure(figsize=(6, 4.5))
    for name, (model, thr) in models.items():
        proba = model.predict_proba(X)[:, 1]
        out[name] = {"threshold": thr, "at_tuned_threshold": summarise(y, proba, amt, thr),
                     "at_0.5": summarise(y, proba, amt, 0.5)}
        prec, rec, _ = precision_recall_curve(y, proba)
        plt.plot(rec, prec, label=f"{name} (PR-AUC={out[name]['at_tuned_threshold']['pr_auc']})")
        if name == "lightgbm":
            pred = (proba >= thr).astype(int)
            cm = confusion_matrix(y, pred)
            out[name]["confusion_matrix"] = {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                                             "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}
            caught = amt[(y == 1) & (pred == 1)].sum()
            out[name]["fraud_dollars_caught_pct"] = round(100 * caught / amt[y == 1].sum(), 1)

    plt.axhline(y.mean(), ls="--", c="grey", label=f"random (={y.mean():.4f})")
    plt.xlabel("Recall"), plt.ylabel("Precision"), plt.title("Precision-Recall curve (test set)")
    plt.legend(loc="lower left"), plt.tight_layout()
    plt.savefig(ARTIFACTS / "pr_curve.png", dpi=150)

    lgb = out["lightgbm"]["confusion_matrix"]
    ConfusionMatrixDisplay(np.array([[lgb["tn"], lgb["fp"]], [lgb["fn"], lgb["tp"]]]),
                           display_labels=["legit", "fraud"]).plot(cmap="Blues", values_format="d")
    plt.title(f"LightGBM @ threshold {meta['threshold']} (test)"), plt.tight_layout()
    plt.savefig(ARTIFACTS / "confusion_matrix.png", dpi=150)

    (ARTIFACTS / "test_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()