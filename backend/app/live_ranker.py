import pickle
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .database import get_connection


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "checkpoints/lightgbm/lightgbm_lambdarank_v1.pkl"
CONFIG_PATH = ROOT / "checkpoints/lightgbm/lightgbm_feature_config.pkl"


@lru_cache(maxsize=1)
def load_ranker():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(CONFIG_PATH, "rb") as f:
        config = pickle.load(f)

    return model, config


def rank_articles(customer_id: str, article_ids: list[str]):
    if not article_ids:
        return []

    model, config = load_ranker()

    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT
                    cf.customer_purchase_count,
                    cf.customer_unique_articles,
                    cf.customer_avg_price,
                    cf.customer_recency_days,
                    c.age
                FROM customer_features cf
                JOIN customers c
                    ON c.customer_id = cf.customer_id
                WHERE cf.customer_id = %s
            """, (customer_id,))

            customer_row = cursor.fetchone()

            if customer_row is None:
                return []

            cursor.execute("""
                SELECT
                    a.article_id,
                    af.article_purchase_count,
                    af.article_unique_customers,
                    af.article_avg_price,
                    a.index_group_name,
                    a.product_type_no,
                    a.colour_group_code
                FROM articles a
                JOIN article_features af
                    ON a.article_id = af.article_id
                WHERE a.article_id = ANY(%s)
            """, (article_ids,))

            article_rows = cursor.fetchall()

    article_features = {
        row[0]: row[1:]
        for row in article_rows
    }

    records = []
    valid_article_ids = []

    for article_id in article_ids:
        features = article_features.get(article_id)

        if features is None:
            continue

        records.append(list(customer_row) + list(features))
        valid_article_ids.append(article_id)

    if not records:
        return []

    feature_columns = config["feature_columns"]
    categorical_columns = config["categorical_columns"]

    df = pd.DataFrame(records, columns=feature_columns)

    # Preserve the exact category ordering used during training.
    training_categories = model.booster_.pandas_categorical

    for column, categories in zip(
        categorical_columns,
        training_categories
    ):
        df[column] = pd.Categorical(
            df[column],
            categories=categories
        )

    # Ensure LightGBM receives numeric non-categorical features.
    for column in feature_columns:
        if column not in categorical_columns:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            ).fillna(0)

    df = df[feature_columns]

    scores = model.booster_.predict(
        df,
        num_iteration=model.best_iteration_
    )

    ranked = sorted(
        zip(valid_article_ids, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        {
            "article_id": article_id,
            "ranking_score": float(score)
        }
        for article_id, score in ranked
    ]
