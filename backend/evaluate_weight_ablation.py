
import ast
import csv
import math

import numpy as np
import torch

from backend.app.live_recommender import (
    load_retrieval_assets,
    retrieve_category_similar_articles,
)
from backend.app.liked_recommender import min_max_normalize


DATA_PATH = "outputs/results/category_validation_sample.csv"

# Similarity weights to compare
WEIGHTS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def calculate_metrics(article_ids, ground_truth):
    relevant = set(ground_truth)
    hits = [int(a in relevant) for a in article_ids[:10]]

    precision = sum(hits) / 10
    recall = sum(hits) / len(relevant)
    hit_rate = int(any(hits))

    dcg = sum(
        hit / math.log2(i + 2)
        for i, hit in enumerate(hits)
    )

    idcg = sum(
        1 / math.log2(i + 2)
        for i in range(min(len(relevant), 10))
    )

    ndcg = dcg / idcg if idcg else 0

    return precision, recall, hit_rate, ndcg


def main():
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))

    model, _, mappings = load_retrieval_assets()
    model.eval()

    user_to_idx = mappings["user_to_idx"]
    item_to_idx = mappings["item_to_idx"]

    results = {weight: [] for weight in WEIGHTS}
    top10_overlap_scores = []
    bootstrap_seed = 42

    for case_number, case in enumerate(cases, 1):
        customer_id = case["customer_id"]
        liked_article = case["liked_article_id"]
        ground_truth = ast.literal_eval(
            case["ground_truth_articles"]
        )

        candidates = retrieve_category_similar_articles(
            liked_article, limit=100
        )

        if candidates is None:
            raise RuntimeError(
                f"Missing liked article: {liked_article}"
            )

        candidates = [
            item for item in candidates
            if item["article_id"] != liked_article
            and item["article_id"] in item_to_idx
        ]

        if not candidates or customer_id not in user_to_idx:
            raise RuntimeError(
                f"Missing candidates or user: {customer_id}"
            )

        similarity_scores = [
            float(item["similarity_score"])
            for item in candidates
        ]

        item_indices = [
            item_to_idx[item["article_id"]]
            for item in candidates
        ]

        with torch.no_grad():
            user_vector = model.encode_users(
                torch.tensor(
                    [user_to_idx[customer_id]],
                    dtype=torch.long
                )
            )

            item_vectors = model.encode_items(
                torch.tensor(item_indices, dtype=torch.long)
            )

            customer_scores = (
                user_vector @ item_vectors.T
            ).squeeze(0).tolist()

        normalized_similarity = min_max_normalize(
            similarity_scores
        )
        normalized_customer = min_max_normalize(
            customer_scores
        )

        # Store recommendations separately for each weight.
        # Reset for every customer.
        top10_by_weight = {}

        for weight in WEIGHTS:
            ranked = []

            for i, item in enumerate(candidates):
                score = (
                    weight * normalized_similarity[i]
                    + (1 - weight) * normalized_customer[i]
                )

                ranked.append((item["article_id"], score))

            ranked.sort(key=lambda x: (-x[1], x[0]))

            top10 = [
                article_id
                for article_id, _ in ranked[:10]
            ]

            top10_by_weight[weight] = top10

            results[weight].append(
                calculate_metrics(top10, ground_truth)
            )

        # Compare top-10 product sets for 70/30 and 50/50.
        baseline_top10 = set(top10_by_weight[0.7])
        challenger_top10 = set(top10_by_weight[0.5])

        overlap = len(
            baseline_top10 & challenger_top10
        ) / 10

        top10_overlap_scores.append(overlap)

        if case_number % 50 == 0:
            print(
                f"Evaluated {case_number}/{len(cases)} customers"
            )

    # Experiment 1: Weight ablation
    print("\n=== VALIDATION WEIGHT ABLATION ===")
    print(
        f"{'Similarity':<12} {'Customer':<12} "
        f"{'Precision@10':<15} {'Recall@10':<12} "
        f"{'HitRate@10':<12} {'NDCG@10':<12}"
    )

    for weight in WEIGHTS:
        rows = results[weight]

        averages = [
            sum(row[i] for row in rows) / len(rows)
            for i in range(4)
        ]

        print(
            f"{weight:<12.1f} {1-weight:<12.1f} "
            f"{averages[0]:<15.4f} "
            f"{averages[1]:<12.4f} "
            f"{averages[2]:<12.4f} "
            f"{averages[3]:<12.4f}"
        )

    # Experiment 2: Paired bootstrap
    baseline = np.array(
        [row[3] for row in results[0.7]]
    )

    challenger = np.array(
        [row[3] for row in results[0.5]]
    )

    differences = challenger - baseline

    rng = np.random.default_rng(bootstrap_seed)
    bootstrap_differences = []

    for _ in range(10000):
        indices = rng.integers(
            0, len(differences),
            size=len(differences)
        )

        bootstrap_differences.append(
            differences[indices].mean()
        )

    lower, upper = np.percentile(
        bootstrap_differences, [2.5, 97.5]
    )

    print("\n=== PAIRED BOOTSTRAP: NDCG@10 ===")
    print(f"70/30 NDCG@10: {baseline.mean():.6f}")
    print(f"50/50 NDCG@10: {challenger.mean():.6f}")
    print(
        f"Observed difference: "
        f"{differences.mean():+.6f}"
    )
    print(
        f"95% bootstrap CI: "
        f"[{lower:.6f}, {upper:.6f}]"
    )

    # Experiment 3: Customer-level comparison
    improved = int((differences > 1e-10).sum())
    worsened = int((differences < -1e-10).sum())
    unchanged = len(differences) - improved - worsened

    print("\n=== CUSTOMER-LEVEL NDCG@10 COMPARISON ===")
    print(f"Total customers: {len(differences)}")
    print(f"Improved with 50/50: {improved}")
    print(f"Worsened with 50/50: {worsened}")
    print(f"Unchanged: {unchanged}")

    print(
        f"\nImproved percentage: "
        f"{improved / len(differences) * 100:.2f}%"
    )
    print(
        f"Worsened percentage: "
        f"{worsened / len(differences) * 100:.2f}%"
    )
    print(
        f"Unchanged percentage: "
        f"{unchanged / len(differences) * 100:.2f}%"
    )

    # Experiment 4: Top-10 recommendation overlap
    overlaps = np.array(top10_overlap_scores)

    print("\n=== TOP-10 RECOMMENDATION OVERLAP ===")
    print(f"Customers evaluated: {len(overlaps)}")
    print(f"Average overlap@10: {overlaps.mean():.4f}")
    print(f"Median overlap@10: {np.median(overlaps):.4f}")
    print(
        f"Identical product sets: "
        f"{int((overlaps == 1.0).sum())}"
    )
    print(
        f"Different product sets: "
        f"{int((overlaps < 1.0).sum())}"
    )


if __name__ == "__main__":
    main()
