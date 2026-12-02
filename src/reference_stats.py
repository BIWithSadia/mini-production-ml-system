"""Training-data reference profile, used at serving time (out-of-range warnings, fallback rule)
and by the drift monitor (PSI baseline). Serving never reads training data directly.

Run:  uv run python src/reference_stats.py
Needs: data/train.parquet, artifacts/model.joblib
Out:  artifacts/reference_stats.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data_pipeline import FEATURES, TARGET

ARTIFACTS = Path("artifacts")
N_BINS = 10


def main():
    train = pd.read_parquet("data/train.parquet")
    X = train[FEATURES]
    model = joblib.load(ARTIFACTS / "model.joblib")
    scores = model.predict_proba(X)[:, 1]

    features = {}
    for col in FEATURES:
        s = X[col]
        # Decile edges for PSI; inner edges only, outer bins are open-ended
        edges = np.unique(np.quantile(s, np.linspace(0, 1, N_BINS + 1))[1:-1])
        counts = np.histogram(s, bins=np.concatenate([[-np.inf], edges, [np.inf]]))[0]
        features[col] = {
            "min": float(s.min()), "max": float(s.max()),
            "p01": float(s.quantile(0.01)), "p99": float(s.quantile(0.99)),
            "mean": float(s.mean()), "std": float(s.std()),
            "psi_edges": edges.tolist(),
            "psi_expected_pct": (counts / counts.sum()).tolist(),
        }

    score_edges = np.unique(np.quantile(scores, np.linspace(0, 1, N_BINS + 1))[1:-1])
    score_counts = np.histogram(scores, bins=np.concatenate([[-np.inf], score_edges, [np.inf]]))[0]

    ref = {
        "n_rows": len(train),
        "fraud_rate": float(train[TARGET].mean()),
        # Fallback rule (model down): hold the top 1% of transactions by value for manual review
        "fallback_amount_threshold": float(train["Amount"].quantile(0.99)),
        "features": features,
        "score": {"psi_edges": score_edges.tolist(),
                  "psi_expected_pct": (score_counts / score_counts.sum()).tolist(),
                  "mean": float(scores.mean())},
    }
    (ARTIFACTS / "reference_stats.json").write_text(json.dumps(ref, indent=2))
    print(f"Saved reference stats for {len(FEATURES)} features; "
          f"fallback amount threshold = {ref['fallback_amount_threshold']:.2f}")


if __name__ == "__main__":
    main()