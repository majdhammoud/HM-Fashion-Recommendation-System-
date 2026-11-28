
import torch

from .live_recommender import (
    load_retrieval_assets,
    retrieve_category_similar_articles,
)


def min_max_normalize(values):
    minimum = min(values)
    maximum = max(values)

    if maximum - minimum < 1e-8:
        return [0.5] * len(values)

    return [
        (value - minimum) / (maximum - minimum)
        for value in values
    ]


def recommend_because_you_liked(
    customer_id: str,
    article_id: str,
    limit: int = 10
):
    model, _, mappings = load_retrieval_assets()

    # Find products related to the liked article.
    similar = retrieve_category_similar_articles(
        article_id,
        limit=100
    )

    if similar is None:
        return None

    if not similar:
        return []

    # Remove the selected product.
    similar = [
        item for item in similar
        if item["article_id"] != article_id
    ]

    user_to_idx = mappings["user_to_idx"]
    item_to_idx = mappings["item_to_idx"]

    # Keep products represented in the trained model.
    similar = [
        item for item in similar
        if item["article_id"] in item_to_idx
    ]

    if not similar:
        return []

    similarity_scores = [
        float(item["similarity_score"])
        for item in similar
    ]

    # Known customers receive personalized ranking.
    if customer_id in user_to_idx:
        user_idx = user_to_idx[customer_id]

        item_indices = [
            item_to_idx[item["article_id"]]
            for item in similar
        ]

        model.eval()

        with torch.no_grad():
            user_vector = model.encode_users(
                torch.tensor(
                    [user_idx],
                    dtype=torch.long
                )
            )

            item_vectors = model.encode_items(
                torch.tensor(
                    item_indices,
                    dtype=torch.long
                )
            )

            customer_scores = (
                user_vector @ item_vectors.T
            ).squeeze(0).tolist()

        normalized_customer = min_max_normalize(
            customer_scores
        )

    else:
        # Unknown customers use similarity only.
        customer_scores = [None] * len(similar)
        normalized_customer = [0.0] * len(similar)

    normalized_similarity = min_max_normalize(
        similarity_scores
    )

    personalized = customer_id in user_to_idx

    results = []

    for i, item in enumerate(similar):
        if personalized:
            final_score = (
                0.7 * normalized_similarity[i]
                + 0.3 * normalized_customer[i]
            )
        else:
            final_score = normalized_similarity[i]

        results.append({
            "article_id": item["article_id"],
            "product_name": item["prod_name"],
            "product_type": item["product_type_name"],
            "similarity_score": similarity_scores[i],
            "customer_score": (
                float(customer_scores[i])
                if personalized else None
            ),
            "final_score": round(float(final_score), 6),
        })

    results.sort(
        key=lambda item: (
            -item["final_score"],
            item["article_id"]
        )
    )

    return results[:limit]
