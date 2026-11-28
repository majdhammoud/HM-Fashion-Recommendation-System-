"""Train LightGBM v2 on frozen Two-Tower FAISS candidates."""

from pathlib import Path
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from backend.app.database import get_connection
from backend.app.live_recommender import retrieve_articles
from backend.app.ranking_data_loader_v2 import load_ranking_features
from backend.app.ranking_features_v2 import (
    build_cross_features,
    CROSS_FEATURE_COLUMNS,
)

ROOT = Path(__file__).resolve().parents[2]
VALIDATION_FILE = ROOT / "data" / "processed" / "validation.csv"
OUTPUT_DIR = ROOT / "checkpoints" / "lightgbm_v2"

FEATURE_COLUMNS = [
    "retrieval_score",
    "customer_purchase_count",
    "customer_unique_articles",
    "customer_avg_price",
    "customer_recency_days",
    "age",
    "article_purchase_count",
    "article_unique_customers",
    "article_avg_price",
    "index_group_name",
    "product_type_no",
    "colour_group_code",
] + CROSS_FEATURE_COLUMNS

CATEGORICAL_COLUMNS = [
    "index_group_name",
    "product_type_no",
    "colour_group_code",
]


def get_candidates(customer_ids, batch_size=100):
    frames = []

    for start in range(0, len(customer_ids), batch_size):
        batch = customer_ids[start:start + batch_size]
        rows = []

        for customer_id in batch:
            for item in retrieve_articles(customer_id, limit=100) or []:
                rows.append({
                    "customer_id": customer_id,
                    "article_id": str(item["article_id"]).zfill(10),
                    "retrieval_score": item["retrieval_score"],
                })

        if rows:
            frames.append(pd.DataFrame(rows))

        print(
            f"Retrieved {min(start + batch_size, len(customer_ids))}"
            f"/{len(customer_ids)} customers",
            flush=True,
        )

    return pd.concat(frames, ignore_index=True)


def prepare_dataset(events, customer_ids, batch_size=100):
    positive_pairs = set(
        zip(events["customer_id"], events["article_id"])
    )

    candidate_frames = []

    for start in range(0, len(customer_ids), batch_size):
        batch = customer_ids[start:start + batch_size]
        rows = []

        for customer_id in batch:
            for item in retrieve_articles(customer_id, limit=100) or []:
                rows.append({
                    "customer_id": customer_id,
                    "article_id": str(item["article_id"]).zfill(10),
                    "retrieval_score": item["retrieval_score"],
                })

        if not rows:
            continue

        candidates = pd.DataFrame(rows)

        data = load_ranking_features(
            candidates["customer_id"].unique().tolist(),
            candidates["article_id"].unique().tolist(),
        )

        cross = build_cross_features(candidates, **data)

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
                """, (batch,))
                customer_extra = pd.DataFrame(
                    cur.fetchall(),
                    columns=[
                        "customer_id",
                        "customer_unique_articles",
                        "customer_recency_days",
                        "age",
                    ],
                )

                article_ids = candidates["article_id"].unique().tolist()

                cur.execute("""
                    SELECT article_id,
                           article_purchase_count,
                           article_unique_customers
                    FROM article_features
                    WHERE article_id = ANY(%s)
                """, (article_ids,))
                article_extra = pd.DataFrame(
                    cur.fetchall(),
                    columns=[
                        "article_id",
                        "article_purchase_count",
                        "article_unique_customers",
                    ],
                )

        cross = cross.merge(
            customer_extra,
            on="customer_id",
            how="left",
            validate="many_to_one",
        )

        cross = cross.merge(
            article_extra,
            on="article_id",
            how="left",
            validate="many_to_one",
        )

        assert cross.columns.is_unique, "Duplicate feature columns detected"
        missing = set(FEATURE_COLUMNS) - set(cross.columns)
        assert not missing, f"Missing features: {missing}"

        cross["label"] = [
            int((u, a) in positive_pairs)
            for u, a in zip(cross["customer_id"], cross["article_id"])
        ]

        candidate_frames.append(cross)

        print(
            f"Prepared {min(start + batch_size, len(customer_ids))}"
            f"/{len(customer_ids)} customers",
            flush=True,
        )

    return pd.concat(candidate_frames, ignore_index=True)


def ndcg_at_10(frame, predictions):
    frame = frame.copy()
    frame["prediction"] = predictions

    scores = []

    for _, group in frame.groupby("customer_id", sort=False):
        ranked = group.nlargest(10, "prediction")
        gains = ranked["label"].to_numpy()

        discounts = np.log2(np.arange(2, len(gains) + 2))
        dcg = np.sum(gains / discounts)

        ideal = np.sort(group["label"].to_numpy())[::-1][:10]
        ideal_discounts = np.log2(np.arange(2, len(ideal) + 2))
        idcg = np.sum(ideal / ideal_discounts)

        scores.append(float(dcg / idcg) if idcg > 0 else 0.0)

    return float(np.mean(scores))


def main():
    start_time = time.perf_counter()

    events = pd.read_csv(
        VALIDATION_FILE,
        dtype={"customer_id": str, "article_id": str},
        parse_dates=["t_dat"],
    )

    events["article_id"] = events["article_id"].str.zfill(10)

    train_events = events[
        (events["t_dat"] >= "2020-08-27")
        & (events["t_dat"] <= "2020-09-03")
    ].copy()

    val_events = events[
        (events["t_dat"] >= "2020-09-04")
        & (events["t_dat"] <= "2020-09-08")
    ].copy()

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT customer_id FROM customer_features")
            known_users = {row[0] for row in cur.fetchall()}

    train_users = sorted(
        set(train_events["customer_id"]) & known_users
    )
    rng = np.random.default_rng(42)
    train_users = sorted(
        rng.choice(
            train_users,
            size=min(2000, len(train_users)),
            replace=False,
        ).tolist()
    )

    val_users = sorted(
        set(val_events["customer_id"]) & known_users
    )
    val_users = sorted(
        rng.choice(
            val_users,
            size=min(500, len(val_users)),
            replace=False,
        ).tolist()
    )

    print("Eligible training customers:", len(train_users))
    print("Eligible validation customers:", len(val_users))

    cache_dir = ROOT / "outputs" / "lightgbm_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_cache = cache_dir / "train_candidates.pkl"
    val_cache = cache_dir / "validation_candidates.pkl"

    if train_cache.exists():
        print("\nLoading cached training candidates...")
        train = pd.read_pickle(train_cache)
    else:
        print("\nPreparing training candidates...")
        train = prepare_dataset(train_events, train_users)
        train.to_pickle(train_cache)
        print("Training candidates cached.")

    if val_cache.exists():
        print("\nLoading cached validation candidates...")
        val = pd.read_pickle(val_cache)
    else:
        print("\nPreparing validation candidates...")
        val = prepare_dataset(val_events, val_users)
        val.to_pickle(val_cache)
        print("Validation candidates cached.")

    print("Training candidate rows:", len(train))
    print("Training positive labels:", int(train["label"].sum()))
    print("Validation candidate rows:", len(val))
    print("Validation positive labels:", int(val["label"].sum()))

    train_positive_users = set(
        train.loc[train["label"] == 1, "customer_id"]
    )

    train_fit = train[
        train["customer_id"].isin(train_positive_users)
    ].copy()

    if train_fit.empty:
        raise RuntimeError("No positive training groups were retrieved.")

    categories = {}

    for column in CATEGORICAL_COLUMNS:
        combined = pd.concat(
            [train_fit[column], val[column]],
            ignore_index=True,
        ).astype("string").fillna("UNKNOWN")

        categories[column] = sorted(combined.unique().tolist())

        train_fit[column] = pd.Categorical(
            train_fit[column].astype("string").fillna("UNKNOWN"),
            categories=categories[column],
        )

        val[column] = pd.Categorical(
            val[column].astype("string").fillna("UNKNOWN"),
            categories=categories[column],
        )

    for frame in [train_fit, val]:
        for column in FEATURE_COLUMNS:
            if column not in CATEGORICAL_COLUMNS:
                frame[column] = pd.to_numeric(
                    frame[column], errors="coerce"
                ).fillna(0)

    train_fit = train_fit.sort_values(
        "customer_id", kind="stable"
    ).reset_index(drop=True)

    val = val.sort_values(
        "customer_id", kind="stable"
    ).reset_index(drop=True)

    train_groups = (
        train_fit.groupby("customer_id", sort=False)
        .size()
        .tolist()
    )

    val_groups = (
        val.groupby("customer_id", sort=False)
        .size()
        .tolist()
    )

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        random_state=42,
        verbosity=-1,
    )

    print("\nTraining LightGBM v2...")

    model.fit(
        train_fit[FEATURE_COLUMNS],
        train_fit["label"],
        group=train_groups,
        eval_set=[(
            val[FEATURE_COLUMNS],
            val["label"],
        )],
        eval_group=[val_groups],
        eval_at=[10],
        categorical_feature=CATEGORICAL_COLUMNS,
        callbacks=[lgb.early_stopping(30, verbose=True)],
    )

    predictions = model.predict(val[FEATURE_COLUMNS])

    ranked_ndcg = ndcg_at_10(val, predictions)
    retrieval_ndcg = ndcg_at_10(
        val, val["retrieval_score"].to_numpy()
    )

    print("\nRESULTS")
    print(f"Retrieval-only NDCG@10: {retrieval_ndcg:.6f}")
    print(f"LightGBM v2 NDCG@10: {ranked_ndcg:.6f}")
    print(f"Best iteration: {model.best_iteration_}")
    print(
        f"Total runtime: "
        f"{(time.perf_counter() - start_time) / 60:.2f} minutes"
    )

    if (OUTPUT_DIR / "ranker_v2.pkl").exists():
        raise FileExistsError(
            "LightGBM v2 checkpoint already exists; refusing to overwrite."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_DIR / "ranker_v2.pkl", "wb") as f:
        pickle.dump(model, f)

    with open(OUTPUT_DIR / "feature_config.pkl", "wb") as f:
        pickle.dump({
            "feature_columns": FEATURE_COLUMNS,
            "categorical_columns": CATEGORICAL_COLUMNS,
            "categories": categories,
        }, f)

    print("\nSaved LightGBM v2 separately.")
    print("Existing LightGBM v1 was not modified.")


if __name__ == "__main__":
    main()
