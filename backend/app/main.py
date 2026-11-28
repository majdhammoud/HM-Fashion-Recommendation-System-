from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .recommender import RecommendationService
from .schemas import HealthResponse, RecommendationResponse

from fastapi import HTTPException
from .crud import get_customer_history, get_article_by_id, get_articles_by_ids

from .live_recommender import (
    retrieve_articles,
    retrieve_category_similar_articles,
    load_retrieval_assets,
    load_article_metadata,
    load_centered_item_embeddings,
)

from .live_ranker_v2 import load_ranker_v2
import logging
from .live_pipeline import recommend_live
from .liked_recommender import recommend_because_you_liked

service = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service

    logger = logging.getLogger("uvicorn.error")

    # Initialize the recommendation service
    service = RecommendationService()
    logger.info("Recommendation service loaded")

    # Load Two-Tower model, FAISS index and mappings
    load_retrieval_assets()
    logger.info("Two-Tower model and FAISS index loaded")

    # Load article metadata
    load_article_metadata()
    logger.info("Article metadata loaded")

    # Precompute and cache item embeddings
    load_centered_item_embeddings()
    logger.info("Centered item embeddings loaded")

    # Load LightGBM v2 ranking model
    load_ranker_v2()
    logger.info("LightGBM v2 ranker loaded")

    logger.info("All recommendation assets are ready")

    yield

    service = None


app = FastAPI(
    title="H&M Fashion Recommender API",
    description="Hybrid fashion recommendation system",
    version="1.0.0",
    lifespan=lifespan
)



# Allow the Next.js frontend to access the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"]
)

@app.get("/")
def home():
    return {
        "message": "H&M Fashion Recommender API",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "healthy",
        "model": "Two-Tower + Category-Aware + LightGBM (RRF)"
    }


@app.get(
    "/recommendations/{customer_id}",
    response_model=RecommendationResponse
)
def get_recommendations(
    customer_id: str,
    limit: int = Query(default=20, ge=1, le=100)
):
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation service is not ready"
        )

    return service.recommend(customer_id, limit=limit)


@app.get("/customers/{customer_id}/history")
def customer_history(customer_id: str, limit: int = 20):
    if limit < 1 or limit > 100:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 100.",
        )

    history = get_customer_history(customer_id, limit)

    return {
        "customer_id": customer_id,
        "total": len(history),
        "history": history,
    }


@app.get("/articles/{article_id}")
def article_details(article_id: str):
    article = get_article_by_id(article_id)

    if article is None:
        raise HTTPException(
            status_code=404,
            detail="Article not found.",
        )

    return article



@app.get("/recommendations/live/{customer_id}")
def get_live_recommendations(customer_id: str, limit: int = 20):
    if not 1 <= limit <= 100:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 100"
        )

    ranked_results = recommend_live(
        customer_id,
        limit=limit
    )

    if not ranked_results:
        if service is None:
            raise HTTPException(
                status_code=503,
                detail="Recommendation service is not ready"
            )

        recommendations = []

        for article_id in service.popular_articles:
            article = service.get_article(article_id)

            if article is not None:
                recommendations.append(article)

            if len(recommendations) >= limit:
                break

        return {
            "customer_id": customer_id,
            "source": "popularity_fallback",
            "total": len(recommendations),
            "recommendations": recommendations
        }

    article_ids = [
        item["article_id"]
        for item in ranked_results
    ]

    article_details = get_articles_by_ids(article_ids)

    recommendations = []

    for item in ranked_results:
        article_id = item["article_id"]
        metadata = article_details.get(article_id, {})

        recommendations.append({
            "article_id": article_id,
            "retrieval_score": item["retrieval_score"],
            "ranking_score": item["ranking_score"],
            **metadata
        })

    return {
        "customer_id": customer_id,
        "source": "two_tower_faiss_lightgbm_live",
        "total": len(recommendations),
        "recommendations": recommendations
    }


@app.get("/articles/{article_id}/similar")
def get_similar_articles(
    article_id: str,
    limit: int = Query(default=10, ge=1, le=50)
):
    # Step 1: Verify the requested article exists.
    article = get_article_by_id(article_id)

    if article is None:
        raise HTTPException(
            status_code=404,
            detail="Article not found."
        )

    # Step 2: Retrieve category-aware similar products.
    similar = retrieve_category_similar_articles(
        article_id,
        limit=limit
    )

    if similar is None:
        raise HTTPException(
            status_code=404,
            detail="Article not available in the similarity model."
        )

    # Step 3: Get article IDs for database lookup.
    article_ids = [
        item["article_id"]
        for item in similar
    ]

    # Step 4: Fetch product metadata and image URLs.
    article_details = get_articles_by_ids(article_ids)

    # Step 5: Combine similarity scores with product metadata.
    enriched_products = []

    for item in similar:
        metadata = article_details.get(item["article_id"], {})

        enriched_products.append({
            **item,
            "product_name": metadata.get(
                "product_name", item["prod_name"]
            ),
            "product_type": metadata.get(
                "product_type", item["product_type_name"]
            ),
            "product_group": metadata.get("product_group"),
            "colour": metadata.get(
                "colour", item["colour_group_name"]
            ),
            "image_url": metadata.get("image_url")
        })

    # Step 6: Return enriched recommendations.
    return {
        "article_id": article_id,
        "source": "two_tower_centered_cosine_category_aware",
        "total": len(enriched_products),
        "similar_products": enriched_products
    }


@app.get(
    "/recommendations/because-you-liked/{customer_id}/{article_id}"
)
def get_because_you_liked(
    customer_id: str,
    article_id: str,
    limit: int = Query(default=10, ge=1, le=50)
):
    # Validate the selected article.
    article = get_article_by_id(article_id)

    if article is None:
        raise HTTPException(
            status_code=404,
            detail="Article not found."
        )

    # Generate personalized similar-product recommendations.
    recommendations = recommend_because_you_liked(
        customer_id=customer_id,
        article_id=article_id,
        limit=limit
    )

    if recommendations is None:
        raise HTTPException(
            status_code=404,
            detail="Article not available in the recommendation model."
        )

    # Retrieve product information and images.
    article_ids = [
        item["article_id"]
        for item in recommendations
    ]

    article_details = get_articles_by_ids(article_ids)

    enriched = []

    for item in recommendations:
        metadata = article_details.get(
            item["article_id"], {}
        )

        enriched.append({
            **item,
            "product_name": metadata.get(
                "product_name",
                item["product_name"]
            ),
            "product_type": metadata.get(
                "product_type",
                item["product_type"]
            ),
            "product_group": metadata.get("product_group"),
            "colour": metadata.get("colour"),
            "image_url": metadata.get("image_url")
        })

    return {
        "customer_id": customer_id,
        "liked_article_id": article_id,
        "recommendation_type": "because_you_liked",
        "total_recommendations": len(enriched),
        "recommendations": enriched
    }
import time
from fastapi import Request


@app.middleware("http")
async def log_request_latency(request: Request, call_next):
    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        duration_ms = (time.perf_counter() - start_time) * 1000
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")

        logging.getLogger("uvicorn.error").info(
            "Method=%s | Endpoint=%s | Status=%s | Latency=%.2f ms",
            request.method,
            endpoint,
            status_code,
            duration_ms
        )

