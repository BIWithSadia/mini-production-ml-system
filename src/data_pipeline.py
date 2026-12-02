"""Phase 1 - ingestion, validation and leak-free temporal split.

Run:  python src/data_pipeline.py
Out:  data/train.parquet, data/val.parquet, data/test.parquet, artifacts/split_report.json
"""
import json
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/creditcard.csv")
OUT_DIR = Path("data")
ARTIFACTS = Path("artifacts")

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
TIME_COL = "Time"
TRAIN_Q, VAL_Q = 0.70, 0.85  # time-quantile cutoffs: 70% train / 15% val / 15% test


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = set(FEATURES + [TARGET, TIME_COL])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df[list(expected)].isna().any().any():
        raise ValueError("Unexpected nulls in raw data")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be binary 0/1")
    return df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)


def temporal_split(df: pd.DataFrame):
    """Split on Time values (not row index) so no timestamp lands in two partitions."""
    t1, t2 = df[TIME_COL].quantile([TRAIN_Q, VAL_Q])
    train = df[df[TIME_COL] <= t1]
    val = df[(df[TIME_COL] > t1) & (df[TIME_COL] <= t2)]
    test = df[df[TIME_COL] > t2]
    # Drop exact duplicate rows inside train only; val/test stay as production would see them
    train = train.drop_duplicates()
    return train, val, test, float(t1), float(t2)


def leakage_audit(train, val, test) -> dict:
    return {
        "train_max_time_lt_val_min": bool(train[TIME_COL].max() < val[TIME_COL].min()),
        "val_max_time_lt_test_min": bool(val[TIME_COL].max() < test[TIME_COL].min()),
        "time_not_used_as_feature": TIME_COL not in FEATURES,
    }


def main():
    df = load_raw()
    train, val, test, t1, t2 = temporal_split(df)

    report = {"cutoffs_seconds": {"train_end": t1, "val_end": t2}, "partitions": {}}
    for name, part in [("train", train), ("val", val), ("test", test)]:
        report["partitions"][name] = {
            "rows": len(part),
            "fraud": int(part[TARGET].sum()),
            "fraud_rate_pct": round(100 * part[TARGET].mean(), 3),
            "time_range": [float(part[TIME_COL].min()), float(part[TIME_COL].max())],
        }
        part.to_parquet(OUT_DIR / f"{name}.parquet", index=False)

    report["leakage_audit"] = leakage_audit(train, val, test)
    if not all(report["leakage_audit"].values()):
        raise RuntimeError(f"Leakage audit failed: {report['leakage_audit']}")

    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "split_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
