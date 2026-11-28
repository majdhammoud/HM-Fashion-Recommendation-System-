from pathlib import Path
import pickle
import numpy as np
import pandas as pd

from backend.app.database import get_connection
from backend.app.live_ranker import rank_articles

ROOT = Path.cwd()
CACHE = ROOT / "outputs" / "lightgbm_v2" / "validation_candidates.pkl"
MODEL = ROOT / "checkpoints" / "lightgbm_v2" / "ranker_v2.pkl"
CONFIG = ROOT / "checkpoints" / "lightgbm_v2" / "feature_config.pkl"

with open(MODEL, "rb") as f:
    model = pickle.load(f)

with open(CONFIG, "rb") as f:
    config = pickle.load(f)

df = pd.read_pickle(CACHE)
features = config["feature_columns"]

for col in config["categorical_columns"]:
    df[col] = pd.Categorical(
        df[col].astype("string").fillna("UNKNOWN"),
        categories=config["categories"][col],
    )

for col in features:
    if col not in config["categorical_columns"]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).fillna(0)

df["v2_score"] = model.predict(df[features])

# Existing production LightGBM v1:
# Use the same candidates and customer IDs.
v1_scores = {}

for customer_id, group in df.groupby("customer_id", sort=False):
    article_ids = group["article_id"].tolist()
    ranked = rank_articles(customer_id, article_ids)

    for row in ranked:
        v1_scores[(customer_id, row["article_id"])] = row["ranking_score"]

df["v1_score"] = [
    v1_scores.get((u, a), float("-inf"))
    for u, a in zip(df["customer_id"], df["article_id"])
]

def evaluate(frame, score_column):
    ndcgs = []
    recalls = []
    recommended = set()

    for customer_id, group in frame.groupby("customer_id", sort=False):
        ranked = group.sort_values(
            score_column, ascending=False, kind="stable"
        )

        top10 = ranked.head(10)
        top20 = ranked.head(20)

        recommended.update(top20["article_id"])

        positives = int(group["label"].sum())

        if positives == 0:
            ndcgs.append(0.0)
            recalls.append(0.0)
            continue

        labels = top10["label"].to_numpy()
        dcg = np.sum(
            labels / np.log2(np.arange(2, len(labels) + 2))
        )

        ideal = np.ones(min(positives, 10))
        idcg = np.sum(
            ideal / np.log2(np.arange(2, len(ideal) + 2))
        )

        ndcgs.append(float(dcg / idcg))
        recalls.append(
            float(top20["label"].sum()) / positives
        )

    return {
        "NDCG@10": float(np.mean(ndcgs)),
        "Candidate Recall@20": float(np.mean(recalls)),
        "Unique recommended articles": len(recommended),
    }

print("\nEVALUATION RESULTS")
for name, column in [
    ("Two-Tower retrieval", "retrieval_score"),
    ("LightGBM v1", "v1_score"),
    ("LightGBM v2", "v2_score"),
]:
    result = evaluate(df, column)
    print(f"\n{name}")
    for metric, value in result.items():
        print(f"  {metric}: {value:.6f}" if isinstance(value, float)
              else f"  {metric}: {value}")

print("\nEvaluation complete.")
