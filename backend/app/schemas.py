from typing import List, Optional
from pydantic import BaseModel


class Article(BaseModel):
    article_id: str
    product_name: str
    product_type: Optional[str] = None
    product_group: Optional[str] = None
    colour: Optional[str] = None
    image_url: Optional[str] = None


class RecommendationResponse(BaseModel):
    customer_id: str
    recommendation_type: str
    total_recommendations: int
    recommendations: List[Article]


class HealthResponse(BaseModel):
    status: str
    model: str
