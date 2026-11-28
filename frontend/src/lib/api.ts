
export interface Article {
  article_id: string;
  product_name: string;
  product_type: string | null;
  product_group: string | null;
  colour: string | null;
  image_url: string | null;
  retrieval_score?: number;
  ranking_score?: number;
}

export interface RecommendationResponse {
  customer_id: string;
  recommendation_type: string;
  total_recommendations: number;
  recommendations: Article[];
  source?: string;
  total?: number;
}

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export async function getRecommendations(
  customerId: string,
  limit: number = 20
): Promise<RecommendationResponse> {
  // First attempt: live Two-Tower + FAISS + LightGBM.
  const liveResponse = await fetch(
    `${API_URL}/recommendations/live/${encodeURIComponent(customerId)}?limit=${limit}`,
    { cache: "no-store" }
  );

  if (liveResponse.ok) {
    const data = await liveResponse.json();

    // Normalize the live API response for the existing frontend.
    return {
      customer_id: data.customer_id,
      recommendation_type:
        data.source === "popularity_fallback"
          ? "popularity_fallback"
          : "personalized_live",
      total_recommendations: data.total,
      recommendations: data.recommendations,
      source: data.source,
      total: data.total,
    };
  }

  // Only fall back when the live API returns 404.
  if (liveResponse.status !== 404) {
    throw new Error(
      `Failed to fetch live recommendations: ${liveResponse.status}`
    );
  }

  // Unknown customer: use the existing popularity fallback endpoint.
  const fallbackResponse = await fetch(
    `${API_URL}/recommendations/${encodeURIComponent(customerId)}?limit=${limit}`,
    { cache: "no-store" }
  );

  if (!fallbackResponse.ok) {
    throw new Error(
      `Failed to fetch fallback recommendations: ${fallbackResponse.status}`
    );
  }

  const fallbackData = await fallbackResponse.json();

  return {
    ...fallbackData,
    recommendation_type: "popularity_fallback",
  };
}

export async function checkBackendHealth(): Promise<boolean> {
  try {
    const response = await fetch(`${API_URL}/health`, {
      cache: "no-store",
    });

    return response.ok;
  } catch {
    return false;
  }
}

export interface SimilarProduct {
  article_id: string;
  prod_name: string;
  product_type_name: string;
  colour_group_name: string;
  similarity_score: number;

  // Additional product details from PostgreSQL
  product_name: string;
  product_type: string | null;
  product_group: string | null;
  colour: string | null;
  image_url: string | null;
}

export interface SimilarProductsResponse {
  article_id: string;
  source: string;
  total: number;
  similar_products: SimilarProduct[];
}

export async function getSimilarProducts(
  articleId: string,
  limit: number = 10
): Promise<SimilarProductsResponse> {
  const response = await fetch(
    `${API_URL}/articles/${encodeURIComponent(articleId)}/similar?limit=${limit}`,
    { cache: "no-store" }
  );

  if (!response.ok) {
    throw new Error(
      `Failed to fetch similar products: ${response.status}`
    );
  }

  return response.json();
}


export interface BecauseYouLikedProduct {
  article_id: string;
  product_name: string;
  product_type: string | null;
  product_group: string | null;
  colour: string | null;
  image_url: string | null;
  similarity_score: number;
  customer_score: number | null;
  final_score: number;
}

export interface BecauseYouLikedResponse {
  customer_id: string;
  liked_article_id: string;
  recommendation_type: string;
  total_recommendations: number;
  recommendations: BecauseYouLikedProduct[];
}

export async function getBecauseYouLiked(
  customerId: string,
  articleId: string,
  limit: number = 10
): Promise<BecauseYouLikedResponse> {
  const response = await fetch(
    `${API_URL}/recommendations/because-you-liked/${encodeURIComponent(customerId)}/${encodeURIComponent(articleId)}?limit=${limit}`,
    {
      cache: "no-store",
    }
  );

  if (!response.ok) {
    throw new Error(
      `Failed to fetch Because You Liked recommendations: ${response.status}`
    );
  }

  return response.json();
}

export interface PurchaseHistoryItem extends Article {
  interaction_date: string;
  price: number | null;
}

export interface PurchaseHistoryResponse {
  customer_id: string;
  total: number;
  history: PurchaseHistoryItem[];
}

export async function getPurchaseHistory(
  customerId: string,
  limit: number = 20
): Promise<PurchaseHistoryResponse> {
  const response = await fetch(
    `${API_URL}/customers/${encodeURIComponent(customerId)}/history?limit=${limit}`,
    { cache: "no-store" }
  );

  if (!response.ok) {
    throw new Error(
      `Failed to fetch purchase history: ${response.status}`
    );
  }

  return response.json();
}

