
import random

from .live_recommender import retrieve_articles
from .live_ranker import rank_articles
from .live_ranker_v2 import rank_articles_v2


def recommend_live(customer_id: str, limit: int = 20):
    # Step 1: Retrieve top 100 candidates using Two-Tower + FAISS.
    candidates = retrieve_articles(customer_id, limit=100)

    if not candidates:
        return []

    # Step 2: Extract candidate article IDs.
    article_ids = [
        candidate["article_id"]
        for candidate in candidates
    ]

    # Step 3: Rank candidates using LightGBM.
    try:
        ranked = rank_articles_v2(customer_id, candidates)
    except Exception:
        import logging
        logging.exception(
            "LightGBM v2 failed; falling back to LightGBM v1"
        )
        ranked = rank_articles(customer_id, article_ids)

    # Step 4: Preserve FAISS retrieval scores.
    retrieval_scores = {
        candidate["article_id"]: candidate["retrieval_score"]
        for candidate in candidates
    }

    # Step 5: Add controlled variation.
    # Always preserve the highest-ranked products.
    fixed_count = min(5, limit, len(ranked))
    fixed_items = ranked[:fixed_count]

    # Explore among the next highest-ranked candidates.
    pool_end = min(len(ranked), max(limit * 2, 30))
    remaining_pool = ranked[fixed_count:pool_end]

    remaining_count = min(
        limit - fixed_count,
        len(remaining_pool)
    )

    sampled_items = random.sample(
        remaining_pool,
        remaining_count
    )

    # Restore the original LightGBM ranking order.
    selected_ids = {
        item["article_id"]
        for item in fixed_items + sampled_items
    }

    selected_items = [
        item for item in ranked
        if item["article_id"] in selected_ids
    ]

    # Step 6: Return selected recommendations.
    results = []

    for item in selected_items:
        article_id = item["article_id"]

        results.append({
            "article_id": article_id,
            "retrieval_score": float(
                retrieval_scores[article_id]
            ),
            "ranking_score": item["ranking_score"]
        })

    return results
