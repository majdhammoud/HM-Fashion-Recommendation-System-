from functools import lru_cache
from pathlib import Path
import pickle

import faiss
import torch
import torch.nn.functional as F
import csv

from .two_tower import TwoTowerModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


@lru_cache(maxsize=1)
def load_retrieval_assets():
    with open(CHECKPOINT_DIR / "mf_bpr_mappings.pkl", "rb") as f:
        mappings = pickle.load(f)

    checkpoint = torch.load(
        CHECKPOINT_DIR / "two_tower_inference.pt",
        map_location="cpu",
        weights_only=True,
    )

    model = TwoTowerModel(
        num_users=len(mappings["user_to_idx"]),
        num_items=len(mappings["item_to_idx"]),
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    index = faiss.read_index(
        str(CHECKPOINT_DIR / "two_tower_corrected_faiss.index")
    )

    if index.ntotal != len(mappings["idx_to_item"]):
        raise ValueError("FAISS index and article mappings do not match.")

    return model, index, mappings


def retrieve_articles(customer_id: str, limit: int = 20):
    model, index, mappings = load_retrieval_assets()

    user_idx = mappings["user_to_idx"].get(customer_id)

    if user_idx is None:
        return None

    with torch.inference_mode():
        user_vector = model.encode_users(
            torch.tensor([user_idx], dtype=torch.long)
        ).numpy().astype("float32")

    scores, indices = index.search(
        user_vector,
        min(limit, index.ntotal),
    )

    recommendations = []

    for item_idx, score in zip(indices[0], scores[0]):
        article_id = mappings["idx_to_item"][int(item_idx)]

        recommendations.append({
            "article_id": article_id,
            "retrieval_score": float(score),
        })

    return recommendations

def retrieve_similar_articles(article_id: str, limit: int = 10):
    model, _, mappings = load_retrieval_assets()

    item_to_idx = mappings["item_to_idx"]
    idx_to_item = mappings["idx_to_item"]

    article_id = str(article_id).zfill(10)

    if article_id not in item_to_idx:
        return None

    item_idx = item_to_idx[article_id]

    with torch.inference_mode():
        # Generate embeddings for every article.
        all_item_ids = torch.arange(
            len(item_to_idx),
            dtype=torch.long
        )

        item_vectors = model.encode_items(all_item_ids)

        # Normalize vectors for cosine similarity.
        item_vectors = F.normalize(
            item_vectors,
            p=2,
            dim=1
        )

        # Get selected article's embedding.
        query_vector = item_vectors[item_idx]

        # Calculate cosine similarity.
        similarities = item_vectors @ query_vector

        # Exclude the selected article itself.
        similarities[item_idx] = float("-inf")

        # Retrieve top similar articles.
        k = min(max(limit, 0), len(item_to_idx) - 1)

        scores, indices = torch.topk(
            similarities,
            k=k
        )

    results = []

    for idx, score in zip(indices.tolist(), scores.tolist()):
        results.append({
            "article_id": idx_to_item[idx],
            "similarity_score": round(score, 4)
        })

    return results

@lru_cache(maxsize=1)
def load_article_metadata():
    path = PROJECT_ROOT / "data" / "processed" / "articles_cleaned.csv"

    articles = {}

    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            article_id = str(row["article_id"]).zfill(10)
            articles[article_id] = row

    return articles


@lru_cache(maxsize=1)
def load_centered_item_embeddings():
    model, _, mappings = load_retrieval_assets()

    with torch.inference_mode():
        item_ids = torch.arange(
            len(mappings["item_to_idx"]),
            dtype=torch.long
        )

        vectors = model.encode_items(item_ids)

        # Remove common embedding direction.
        vectors = vectors - vectors.mean(
            dim=0,
            keepdim=True
        )

        # Normalize for cosine similarity.
        vectors = F.normalize(vectors, p=2, dim=1)

    return vectors


def retrieve_category_similar_articles(article_id: str, limit: int = 10):
    _, _, mappings = load_retrieval_assets()
    metadata = load_article_metadata()
    vectors = load_centered_item_embeddings()

    article_id = str(article_id).zfill(10)

    item_to_idx = mappings["item_to_idx"]
    idx_to_item = mappings["idx_to_item"]

    if article_id not in item_to_idx or article_id not in metadata:
        return None

    selected = metadata[article_id]
    selected_type = selected["product_type_name"]
    selected_group = selected["index_group_name"]

    item_idx = item_to_idx[article_id]

    with torch.inference_mode():
        query = vectors[item_idx]
        similarities = vectors @ query

    candidates = []

    for idx in range(len(item_to_idx)):
        candidate_id = str(idx_to_item[idx]).zfill(10)

        if candidate_id == article_id:
            continue

        candidate = metadata.get(candidate_id)

        if candidate is None:
            continue

        # Same product type and index group.
        if (
            candidate["product_type_name"] == selected_type
            and candidate["index_group_name"] == selected_group
        ):
            candidates.append({
                "article_id": candidate_id,
                "prod_name": candidate["prod_name"],
                "product_type_name": candidate["product_type_name"],
                "colour_group_name": candidate["colour_group_name"],
                "similarity_score": round(
                    float(similarities[idx]), 6
                )
            })

    candidates.sort(
        key=lambda x: x["similarity_score"],
        reverse=True
    )

    return candidates[:max(0, limit)]