import time
from unittest.mock import patch
from statistics import mean, median

import numpy as np
import torch

from backend.app.live_recommender import load_retrieval_assets
from backend.app import live_ranker_v2 as ranker

CUSTOMER_ID = "d1c5629d6d7e39067cef9d1092e44016ea94889fa36624fad0123c39de72edb1"

N_RUNS = 20
WARMUP = 5

model, index, mappings = load_retrieval_assets()
rank_model, config = ranker.load_ranker_v2()

user_idx = mappings["user_to_idx"][CUSTOMER_ID]

results = []
timings = {}

original_loader = ranker.load_ranking_features
original_predict = rank_model.predict
original_connection = ranker.get_connection


def timed_loader(*args, **kwargs):
    start = time.perf_counter()
    result = original_loader(*args, **kwargs)
    timings["database"] += (time.perf_counter() - start) * 1000
    return result


class TimedConnection:
    def __enter__(self):
        self.start = time.perf_counter()
        self.connection = original_connection()
        return self.connection.__enter__()

    def __exit__(self, *args):
        try:
            return self.connection.__exit__(*args)
        finally:
            timings["database"] += (
                time.perf_counter() - self.start
            ) * 1000


def timed_predict(*args, **kwargs):
    start = time.perf_counter()
    result = original_predict(*args, **kwargs)
    timings["lightgbm"] += (
        time.perf_counter() - start
    ) * 1000
    return result


with patch.object(ranker, "load_ranking_features", timed_loader), \
     patch.object(ranker, "get_connection", TimedConnection), \
     patch.object(rank_model, "predict", timed_predict):

    for run in range(WARMUP + N_RUNS):
        timings = {"database": 0.0, "lightgbm": 0.0}

        total_start = time.perf_counter()

        # User Tower
        start = time.perf_counter()

        with torch.inference_mode():
            vector = model.encode_users(
                torch.tensor([user_idx], dtype=torch.long)
            ).numpy().astype("float32")

        timings["user_tower"] = (
            time.perf_counter() - start
        ) * 1000

        # FAISS search
        start = time.perf_counter()

        scores, indices = index.search(vector, 100)

        timings["faiss"] = (
            time.perf_counter() - start
        ) * 1000

        # Candidate mapping
        start = time.perf_counter()

        candidates = [
            {
                "article_id": mappings["idx_to_item"][int(i)],
                "retrieval_score": float(s),
            }
            for i, s in zip(indices[0], scores[0])
        ]

        timings["candidate_mapping"] = (
            time.perf_counter() - start
        ) * 1000

        # Actual production ranker
        start = time.perf_counter()

        ranked = ranker.rank_articles_v2(
            CUSTOMER_ID, candidates
        )

        ranking_time = (
            time.perf_counter() - start
        ) * 1000

        timings["feature_processing_and_sorting"] = (
            ranking_time
            - timings["database"]
            - timings["lightgbm"]
        )

        timings["total"] = (
            time.perf_counter() - total_start
        ) * 1000

        assert len(ranked) == 100

        if run >= WARMUP:
            results.append(timings.copy())

print("\nCOMPONENT LATENCY BENCHMARK")
print(f"Warm-up requests: {WARMUP}")
print(f"Measured requests: {N_RUNS}")
print(f"Candidates per request: 100\n")

print(f"{'Component':<35} {'Mean ms':>10} {'Median ms':>12} {'P95 ms':>10}")
print("-" * 72)

for component in results[0]:
    values = [row[component] for row in results]

    print(
        f"{component:<35}"
        f"{mean(values):>10.3f}"
        f"{median(values):>12.3f}"
        f"{np.percentile(values, 95):>10.3f}"
    )
