"""Production LightGBM v2 ranking on FAISS candidates."""

import pickle
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .database import get_connection
from .ranking_data_loader_v2 import load_ranking_features
from .ranking_features_v2 import build_cross_features


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "checkpoints" / "lightgbm_v2"


@lru_cache(maxsize=1)
def load_ranker_v2():
    with open(MODEL_DIR / "ranker_v2.pkl", "rb") as f:
        model = pickle.load(f)

    with open(MODEL_DIR / "feature_config.pkl", "rb") as f:
        config = pickle.load(f)

    return model, config


def rank_articles_v2(customer_id, candidates):
    if not candidates:
        return []

    model, config = load_ranker_v2()

    rows = [
        {
            "customer_id": customer_id,
            "article_id": str(item["article_id"]).zfill(10),
            "retrieval_score": float(item["retrieval_score"]),
        }
        for item in candidates
    ]

    candidate_df = pd.DataFrame(rows)

    data = load_ranking_features(
        [customer_id],
        candidate_df["article_id"].unique().tolist(),
        include_simulated=True,
    )

    features = build_cross_features(candidate_df, **data)

    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT
                    cf.customer_id,
                    cf.customer_unique_articles,
                    cf.customer_recency_days,
                    c.age
                FROM customer_features cf
                JOIN customers c
                    ON c.customer_id = cf.customer_id
                WHERE cf.customer_id = %s
            """, (customer_id,))

            customer_extra = pd.DataFrame(
                cursor.fetchall(),
                columns=[
                    "customer_id",
                    "customer_unique_articles",
                    "customer_recency_days",
                    "age",
                ],
            )

            cursor.execute("""
                SELECT
                    article_id,
                    article_purchase_count,
                    article_unique_customers
                FROM article_features
                WHERE article_id = ANY(%s)
            """, (
                candidate_df["article_id"].unique().tolist(),
            ))

            article_extra = pd.DataFrame(
                cursor.fetchall(),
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

    for column in config["categorical_columns"]:
        values = features[column].astype("string").fillna("UNKNOWN")
        categories = config["categories"][column]

        values = values.where(values.isin(categories), "UNKNOWN")

        features[column] = pd.Categorical(
            values,
            categories=categories,
        )

    for column in config["feature_columns"]:
        if column not in config["categorical_columns"]:
            features[column] = pd.to_numeric(
                features[column], errors="coerce"
            ).fillna(0)

    scores = model.predict(features[config["feature_columns"]])

    ranked = sorted(
        zip(features["article_id"], scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    return [
        {
            "article_id": article_id,
            "ranking_score": float(score),
        }
        for article_id, score in ranked
    ]

