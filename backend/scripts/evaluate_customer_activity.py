"""Evaluate recommendation performance by historical customer activity."""

import json
import time
import pickle

import numpy as np
import pandas as pd

from backend.scripts.evaluate_heldout import (
    prepare_batch,
    evaluate,
    TEST_FILE,
    V2_DIR,
    OUTPUT,
    SAMPLE_SIZE,
    BATCH_SIZE,
)

from backend.app.database import get_connection


def main():
    start = time.perf_counter()

    test = pd.read_csv(
        TEST_FILE,
        dtype={"customer_id": str, "article_id": str},
    )

    test["article_id"] = test["article_id"].str.zfill(10)

    # Load historical customer activity
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT customer_id, customer_purchase_count
                FROM customer_features
            """)

            activity = dict(cur.fetchall())

    # Reuse the original held-out sample
    eligible = sorted(
        set(test["customer_id"]) & set(activity)
    )

    rng = np.random.default_rng(42)

    selected = sorted(
        rng.choice(
            eligible,
            size=min(SAMPLE_SIZE, len(eligible)),
            replace=False,
        ).tolist()
    )

    groups = {
        "low_activity": [
            u for u in selected if activity[u] <= 5
        ],
        "medium_activity": [
            u for u in selected if 6 <= activity[u] <= 20
        ],
        "high_activity": [
            u for u in selected if activity[u] >= 21
        ],
    }

    print("CUSTOMER ACTIVITY DISTRIBUTION")

    for name, customers in groups.items():
        print(f"{name}: {len(customers)} customers")

    test = test[test["customer_id"].isin(selected)]

    ground_truth = {
        customer_id: set(group["article_id"])
        for customer_id, group in test.groupby("customer_id")
    }

    with open(V2_DIR / "ranker_v2.pkl", "rb") as f:
        model = pickle.load(f)

    with open(V2_DIR / "feature_config.pkl", "rb") as f:
        config = pickle.load(f)

    predictions = {
        "two_tower": [],
        "lightgbm_v2": [],
    }

    # Generate predictions using historical features only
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

        for name, column in [
            ("two_tower", "retrieval_score"),
            ("lightgbm_v2", "v2_score"),
        ]:
            part = frame[
                ["customer_id", "article_id", column]
            ].rename(columns={column: "score"})

            predictions[name].append(part)

        print(
            f"Evaluated "
            f"{min(start_idx + BATCH_SIZE, len(selected))}"
            f"/{len(selected)} customers",
            flush=True,
        )

    predictions = {
        name: pd.concat(parts, ignore_index=True)
        for name, parts in predictions.items()
    }

    results = {}

    print("\nCUSTOMER ACTIVITY EVALUATION")

    for group_name, customers in groups.items():

        results[group_name] = {
            "customer_count": len(customers)
        }

        print(f"\n{group_name.upper()}")
        print(f"Customers: {len(customers)}")

        if not customers:
            continue

        for model_name, frame in predictions.items():

            subset = frame[
                frame["customer_id"].isin(customers)
            ]

            metrics = evaluate(subset, ground_truth)

            results[group_name][model_name] = metrics

            print(f"\n  {model_name}")
            print(f"    Recall@20: {metrics['recall_at_20']:.6f}")
            print(f"    NDCG@10:   {metrics['ndcg_at_10']:.6f}")
            print(
                f"    Coverage:  "
                f"{metrics['catalog_coverage_at_20']:.6f}"
            )
            print(
                f"    Evaluated: "
                f"{metrics['evaluated_customers']}"
            )

    results["protocol"] = {
        "sample_size": len(selected),
        "sample_seed": 42,
        "candidate_pool": 100,
        "history_cutoff": "2020-08-26",
        "test_period": "2020-09-09 to 2020-09-22",
        "include_simulated": False,
        "activity_groups": {
            "low": "1-5 purchases",
            "medium": "6-20 purchases",
            "high": "21 or more purchases",
        },
    }

    report = OUTPUT / "customer_activity_evaluation.json"

    report.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(f"\nReport saved: {report}")

    print(
        f"Runtime: "
        f"{(time.perf_counter() - start) / 60:.2f} minutes"
    )


if __name__ == "__main__":
    main()
