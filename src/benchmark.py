"""Latency benchmark against the running API.

Start the server first (separate terminal):
    uv run uvicorn serving.app:app --app-dir src --port 8000
Then run:
    uv run python src/benchmark.py
Out: artifacts/benchmark.json, artifacts/latency_hist.png
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from data_pipeline import FEATURES

URL = "http://127.0.0.1:8000/predict"
N_WARMUP = 20
N_REQUESTS = 500
ARTIFACTS = Path("artifacts")


def main():
    # Real, unseen transactions from the test set
    test = pd.read_parquet("data/test.parquet").sample(N_WARMUP + N_REQUESTS, random_state=42)
    payloads = [{"transaction_id": f"bench-{i}", **{c: float(r[c]) for c in FEATURES}}
                for i, (_, r) in enumerate(test.iterrows())]

    session = requests.Session()  # reuse the connection, like a real client
    for p in payloads[:N_WARMUP]:  # warm-up, not measured
        session.post(URL, json=p).raise_for_status()

    client_ms, server_ms = [], []
    for p in payloads[N_WARMUP:]:
        t0 = time.perf_counter()
        r = session.post(URL, json=p)
        client_ms.append((time.perf_counter() - t0) * 1000)
        r.raise_for_status()
        server_ms.append(r.json()["latency_ms"])

    def pct(x):
        x = np.array(x)
        return {"p50": round(float(np.percentile(x, 50)), 2), "p95": round(float(np.percentile(x, 95)), 2),
                "p99": round(float(np.percentile(x, 99)), 2), "mean": round(float(x.mean()), 2),
                "max": round(float(x.max()), 2)}

    result = {"n_requests": N_REQUESTS, "n_warmup": N_WARMUP, "mode": "sequential, single client, localhost",
              "end_to_end_ms": pct(client_ms), "server_inference_ms": pct(server_ms),
              "throughput_rps": round(N_REQUESTS / (sum(client_ms) / 1000), 1)}
    (ARTIFACTS / "benchmark.json").write_text(json.dumps(result, indent=2))

    plt.figure(figsize=(7, 4))
    plt.hist(client_ms, bins=40)
    for k, ls in [("p50", "-"), ("p95", "--"), ("p99", ":")]:
        plt.axvline(result["end_to_end_ms"][k], color="k", linestyle=ls, label=f"{k} = {result['end_to_end_ms'][k]} ms")
    plt.xlabel("End-to-end latency (ms)"); plt.ylabel("Requests")
    plt.title(f"/predict latency over {N_REQUESTS} requests"); plt.legend(); plt.tight_layout()
    plt.savefig(ARTIFACTS / "latency_hist.png", dpi=150)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()