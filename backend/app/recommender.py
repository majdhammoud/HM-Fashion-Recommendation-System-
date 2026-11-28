import pickle
from pathlib import Path

import pandas as pd


# Locate the project from backend/app/recommender.py
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "outputs" / "results"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"


class RecommendationService:

    def __init__(self):
        # Load customer and article index mappings
        with open(CHECKPOINT_DIR / "mf_bpr_mappings.pkl", "rb") as f:
            mappings = pickle.load(f)

        self.user_to_idx = mappings["user_to_idx"]
        self.idx_to_item = mappings["idx_to_item"]

        # Load saved hybrid recommendations
        with open(
            RESULTS_DIR / "two_tower_hybrid_rrf_top100.pkl", "rb"
        ) as f:
            self.recommendations = pickle.load(f)

        # Load article metadata while preserving leading zeros in IDs
        articles = pd.read_csv(
            DATA_DIR / "articles_cleaned.csv",
            dtype={"article_id": str}
        )

        articles["article_id"] = articles["article_id"].str.zfill(10)
        self.articles = articles.set_index("article_id")

        # Calculate fallback popularity using training data only
        transactions = pd.read_csv(
            DATA_DIR / "train.csv",
            usecols=["article_id"],
            dtype={"article_id": str}
        )

        self.popular_articles = (
            transactions["article_id"]
            .str.zfill(10)
            .value_counts()
            .head(100)
            .index
            .tolist()
        )

    def get_article(self, article_id):
        article_id = str(article_id).zfill(10)

        if article_id not in self.articles.index:
            return None

        article = self.articles.loc[article_id]

        return {
            "article_id": article_id,
            "product_name": str(article["prod_name"]),
            "product_type": str(article["product_type_name"]),
            "product_group": str(article["product_group_name"]),
            "colour": str(article["colour_group_name"]),
            "image_url": (
                f"http://localhost:3000/products/{article_id[:3]}/{article_id}.jpg"
                if (
                    PROJECT_DIR / "frontend" / "public" / "products"
                    / article_id[:3] / f"{article_id}.jpg"
                ).is_file()
                else None
            )
        }

    def recommend(self, customer_id, limit=20):
        customer_idx = self.user_to_idx.get(customer_id)

        # Use hybrid recommendations for customers in the saved results
        if customer_idx is not None and customer_idx in self.recommendations:
            article_indices = self.recommendations[customer_idx]

            article_ids = [
                str(self.idx_to_item[int(idx)]).zfill(10)
                for idx in article_indices
            ]

            recommendation_type = "hybrid"

        else:
            # Fallback for customers without saved recommendations
            article_ids = self.popular_articles
            recommendation_type = "popularity"

        recommendations = []

        for article_id in article_ids:
            article = self.get_article(article_id)

            if article is not None:
                recommendations.append(article)

            if len(recommendations) >= limit:
                break

        return {
            "customer_id": customer_id,
            "recommendation_type": recommendation_type,
            "total_recommendations": len(recommendations),
            "recommendations": recommendations
        }
