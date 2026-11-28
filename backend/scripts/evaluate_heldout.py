"""Held-out test evaluation for Two-Tower, LightGBM v1 and v2."""

from pathlib import Path
import json
import pickle
import time

import numpy as np
import pandas as pd

from backend.app.database import get_connection
from backend.app.live_recommender import retrieve_articles
from backend.app.live_ranker import rank_articles
from backend.app.ranking_data_loader_v2 import load_ranking_features
from backend.app.ranking_features_v2 import build_cross_features

ROOT = Path.cwd()
TEST_FILE = ROOT / "data" / "processed" / "test.csv"
V2_DIR = ROOT / "checkpoints" / "lightgbm_v2"
OUTPUT = ROOT / "outputs" / "lightgbm_v2"
OUTPUT.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 2000
BATCH_SIZE = 100
CATALOG_SIZE = 41408

FEATURE_EXTRA = [
    "customer_unique_articles",
    "customer_recency_days",
    "age",
    "article_purchase_count",
    "article_unique_customers",
]


def prepare_batch(customers):
    rows = []

    for customer_id in customers:
        for item in retrieve_articles(customer_id, limit=100) or []:
            rows.append({
                "customer_id": customer_id,
                "article_id": str(item["article_id"]).zfill(10),
                "retrieval_score": item["retrieval_score"],
            })

    if not rows:
        return pd.DataFrame()

    candidates = pd.DataFrame(rows)

    data = load_ranking_features(
        candidates["customer_id"].unique().tolist(),
        candidates["article_id"].unique().tolist(),
    )

    features = build_cross_features(candidates, **data)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT cf.customer_id,
                       cf.customer_unique_articles,
                       cf.customer_recency_days,
                       c.age
                FROM customer_features cf
                JOIN customers c ON c.customer_id = cf.customer_id
                WHERE cf.customer_id = ANY(%s)
            """, (list(customers),))

            customer_extra = pd.DataFrame(
                cur.fetchall(),
                columns=[
                    "customer_id",
                    "customer_unique_articles",
                    "customer_recency_days",
                    "age",
                ],
            )

            cur.execute("""
                SELECT article_id,
                       article_purchase_count,
                       article_unique_customers
                FROM article_features
                WHERE article_id = ANY(%s)
            """, (
                candidates["article_id"].unique().tolist(),
            ))

            article_extra = pd.DataFrame(
                cur.fetchall(),
                columns=[
                    "article_id",
                    "article_purchase_count",
                    "article_unique_customers",
                ],
            )

    features = features.merge(
        customer_extra,
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    features = features.merge(
        article_extra,
        on="article_id",
        how="left",
        validate="many_to_one",
    )

    return features


def evaluate(predictions, ground_truth):
    recall = []
    ndcg = []
    coverage = set()

    for customer_id, group in predictions.groupby(
        "customer_id", sort=False
    ):
        relevant = ground_truth[customer_id]
        ranked = group.sort_values(
            "score", ascending=False, kind="stable"
        )

        top20 = ranked.head(20)["article_id"].tolist()
        top10 = top20[:10]

        coverage.update(top20)

        hits20 = len(set(top20) & relevant)
        recall.append(hits20 / len(relevant))

        gains = np.array(
            [int(article in relevant) for article in top10]
        )

        dcg = np.sum(
            gains / np.log2(np.arange(2, len(gains) + 2))
        )

        ideal_count = min(len(relevant), 10)

        idcg = np.sum(
            np.ones(ideal_count)
            / np.log2(np.arange(2, ideal_count + 2))
        )

        ndcg.append(float(dcg / idcg) if idcg else 0.0)

    return {
        "recall_at_20": float(np.mean(recall)),
        "ndcg_at_10": float(np.mean(ndcg)),
        "catalog_coverage_at_20": len(coverage) / CATALOG_SIZE,
        "unique_recommended_articles": len(coverage),
        "evaluated_customers": len(recall),
    }


def main():
    start = time.perf_counter()

    test = pd.read_csv(
        TEST_FILE,
        dtype={"customer_id": str, "article_id": str},
    )

    test["article_id"] = test["article_id"].str.zfill(10)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT customer_id FROM customer_features")
            known_users = {row[0] for row in cur.fetchall()}

    eligible = sorted(
        set(test["customer_id"]) & known_users
    )

    rng = np.random.default_rng(42)
    selected = sorted(
        rng.choice(
            eligible,
            size=min(SAMPLE_SIZE, len(eligible)),
            replace=False,
        ).tolist()
    )

    test = test[test["customer_id"].isin(selected)]

    ground_truth = {
        customer_id: set(group["article_id"])
        for customer_id, group in test.groupby("customer_id")
    }

    with open(V2_DIR / "ranker_v2.pkl", "rb") as f:
        model = pickle.load(f)

    with open(V2_DIR / "feature_config.pkl", "rb") as f:
        config = pickle.load(f)

    all_predictions = {
        "two_tower": [],
        "lightgbm_v1": [],
        "lightgbm_v2": [],
    }

    for start_idx in range(0, len(selected), BATCH_SIZE):
        batch = selected[start_idx:start_idx + BATCH_SIZE]
        frame = prepare_batch(batch)

        if frame.empty:
            continue

        for col in config["categorical_columns"]:
            frame[col] = pd.Categorical(
                frame[col].astype("string").fillna("UNKNOWN"),
                categories=config["categories"][col],
            )

        for col in config["feature_columns"]:
            if col not in config["categorical_columns"]:
                frame[col] = pd.to_numeric(
                    frame[col], errors="coerce"
                ).fillna(0)

        frame["v2_score"] = model.predict(
            frame[config["feature_columns"]]
        )

        v1_scores = {}

        for customer_id, group in frame.groupby(
            "customer_id", sort=False
        ):
            ranked = rank_articles(
                customer_id,
                group["article_id"].tolist(),
            )

            for item in ranked:
                v1_scores[
                    (customer_id, str(item["article_id"]).zfill(10))
                ] = item["ranking_score"]

        frame["v1_score"] = [
            v1_scores.get((u, a), float("-inf"))
            for u, a in zip(
                frame["customer_id"], frame["article_id"]
            )
        ]

        for name, column in [
            ("two_tower", "retrieval_score"),
            ("lightgbm_v1", "v1_score"),
            ("lightgbm_v2", "v2_score"),
        ]:
            part = frame[
                ["customer_id", "article_id", column]
            ].rename(columns={column: "score"})

            all_predictions[name].append(part)

        print(
            f"Evaluated {min(start_idx + BATCH_SIZE, len(selected))}"
            f"/{len(selected)} customers",
            flush=True,
        )

    results = {}

    for name, parts in all_predictions.items():
        predictions = pd.concat(parts, ignore_index=True)
        results[name] = evaluate(predictions, ground_truth)

    results["protocol"] = {
        "period": "2020-09-09 to 2020-09-22",
        "sample_size": len(selected),
        "sample_seed": 42,
        "candidate_pool": 100,
        "catalog_size": CATALOG_SIZE,
        "history_cutoff": "2020-08-26",
    }

    report = OUTPUT / "heldout_test_evaluation.json"

    if report.exists():
        raise FileExistsError(
            f"Evaluation report already exists: {report}"
        )

    report.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nFINAL HELD-OUT TEST RESULTS")

    for name in ["two_tower", "lightgbm_v1", "lightgbm_v2"]:
        print(f"\n{name}")
        for metric, value in results[name].items():
            print(f"  {metric}: {value}")

    print(
        f"\nRuntime: "
        f"{(time.perf_counter() - start) / 60:.2f} minutes"
    )

    print(f"Report saved: {report}")


if __name__ == "__main__":
    main()
