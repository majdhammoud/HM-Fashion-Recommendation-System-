
"use client";

import { useEffect, useRef, useState } from "react";
import {
  getRecommendations,
  getSimilarProducts,
  getBecauseYouLiked,
  getPurchaseHistory,
  type PurchaseHistoryItem,
  type Article,
  type RecommendationResponse,
  type SimilarProduct,
  type BecauseYouLikedProduct,
} from "@/lib/api";

const DEMO_CUSTOMER =
  "33107add0f51e74f63836f005ad841955de5655ef9b7558aec4661fbe615a366";

const GUEST_CUSTOMER = "guest_demo";

export default function Home() {
  const [customerId, setCustomerId] = useState(DEMO_CUSTOMER);
  const [result, setResult] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [selectedCategory, setSelectedCategory] = useState("All");
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedProduct, setSelectedProduct] = useState<Article | null>(null);
  const [similarProducts, setSimilarProducts] = useState<SimilarProduct[]>([]);
  const [similarLoading, setSimilarLoading] = useState(false);
  const [similarError, setSimilarError] = useState("");
  const [likedProducts, setLikedProducts] = useState<BecauseYouLikedProduct[]>([]);
  const [likedLoading, setLikedLoading] = useState(false);
  const [likedError, setLikedError] = useState("");
  const [activeTab, setActiveTab] = useState<"recommendations" | "history">("recommendations");
  const [purchaseHistory, setPurchaseHistory] = useState<PurchaseHistoryItem[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");

  // Homepage Because You Liked recommendations
  const [homeLikedAnchor, setHomeLikedAnchor] = useState<PurchaseHistoryItem | null>(null);
  const [homeLikedProducts, setHomeLikedProducts] = useState<BecauseYouLikedProduct[]>([]);
  const [homeLikedLoading, setHomeLikedLoading] = useState(false);
  const [homeLikedCustomer, setHomeLikedCustomer] = useState("");

  const isPersonalized =
    result !== null &&
    result.customer_id !== GUEST_CUSTOMER &&
    (result.recommendation_type === "personalized_live" ||
      result.recommendation_type === "hybrid");

  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  // Automatically show popular products to guest visitors.
  useEffect(() => {
    let active = true;

    async function loadGuestRecommendations() {
      try {
        const data = await getRecommendations(GUEST_CUSTOMER, 20);

        if (active) {
          setResult(data);
        }
      } catch (error) {
        console.error("Failed to load guest recommendations:", error);
      }
    }

    loadGuestRecommendations();

    return () => {
      active = false;
    };
  }, []);

  function openProduct(article: Article) {
    previousFocusRef.current = document.activeElement as HTMLElement;
    setSelectedProduct(article);
  }

  function closeProduct() {
    setSelectedProduct(null);
    requestAnimationFrame(() => previousFocusRef.current?.focus());
  }

  useEffect(() => {
    if (selectedProduct) closeButtonRef.current?.focus();
  }, [selectedProduct]);

  // Fetch similar products whenever the selected article changes.
  useEffect(() => {
    if (!selectedProduct) return;

    let active = true;
    const articleId = selectedProduct.article_id;

    setSimilarLoading(true);
    setSimilarError("");
    setSimilarProducts([]);

    getSimilarProducts(articleId, 10)
      .then((data) => {
        if (active) setSimilarProducts(data.similar_products);
      })
      .catch(() => {
        if (active) setSimilarError("Could not load similar products.");
      })
      .finally(() => {
        if (active) setSimilarLoading(false);
      });

    return () => {
      active = false;
    };
  }, [selectedProduct?.article_id]);


  // Fetch personalized recommendations for the selected product.
  useEffect(() => {
    if (!selectedProduct) return;

    let active = true;

    const articleId = selectedProduct.article_id;
    const activeCustomerId = result?.customer_id;

    setLikedLoading(true);
    setLikedError("");
    setLikedProducts([]);

    if (!activeCustomerId || !isPersonalized) {
      setLikedLoading(false);
      setLikedError("Load customer recommendations first.");
      return;
    }

    getBecauseYouLiked(activeCustomerId, articleId, 10)
      .then((data) => {
        if (active) {
          setLikedProducts(data.recommendations);
        }
      })
      .catch(() => {
        if (active) {
          setLikedError(
            "Could not load personalized product recommendations."
          );
        }
      })
      .finally(() => {
        if (active) {
          setLikedLoading(false);
        }
      });

    return () => {
      active = false;
    };
  }, [selectedProduct?.article_id, result?.customer_id, isPersonalized]);


  /* Close product details popup on Escape key press */
  useEffect(() => {
    if (!selectedProduct) return;

    function handleEscape(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setSelectedProduct(null);
        requestAnimationFrame(() => previousFocusRef.current?.focus());
      }
      if (event.key === "Tab" && dialogRef.current) {
        const focusable = Array.from(
          dialogRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
          )
        );
        if (!focusable.length) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    }

    window.addEventListener("keydown", handleEscape);

    return () => {
      window.removeEventListener("keydown", handleEscape);
    };
  }, [selectedProduct]);

  // Load purchase history for the active customer.
  useEffect(() => {
    if (activeTab !== "history" || !result?.customer_id || !isPersonalized) return;

    let active = true;

    setHistoryLoading(true);
    setHistoryError("");
    setPurchaseHistory([]);

    getPurchaseHistory(result.customer_id, 20)
      .then((data) => {
        if (active) setPurchaseHistory(data.history);
      })
      .catch(() => {
        if (active) setHistoryError("Could not load purchase history.");
      })
      .finally(() => {
        if (active) setHistoryLoading(false);
      });

    return () => {
      active = false;
    };
  }, [activeTab, result?.customer_id, isPersonalized]);

  // Load recommendations based on an actual previous purchase.
  useEffect(() => {
    let active = true;
    const id = result?.customer_id;

    setHomeLikedAnchor(null);
    setHomeLikedProducts([]);
    setHomeLikedCustomer("");
    setHomeLikedLoading(false);

    if (!id || !isPersonalized) return;

    setHomeLikedLoading(true);

    async function loadHomepageLiked(customer: string) {
      try {
        const history = await getPurchaseHistory(customer, 20);
        const seen = new Set<string>();

        for (const anchor of history.history) {
          if (!active) return;
          if (seen.has(anchor.article_id)) continue;
          seen.add(anchor.article_id);

          try {
            const data = await getBecauseYouLiked(
              customer,
              anchor.article_id,
              10
            );

            if (!active) return;

            const products = data.recommendations.filter(
              (product) => product.article_id !== anchor.article_id
            );

            if (products.length > 0) {
              setHomeLikedAnchor(anchor);
              setHomeLikedProducts(products);
              setHomeLikedCustomer(customer);
              break;
            }
          } catch {
            // Try another purchased item if this anchor is unavailable.
          }
        }
      } catch (error) {
        console.error("Could not load homepage recommendations:", error);
      } finally {
        if (active) setHomeLikedLoading(false);
      }
    }

    loadHomepageLiked(id);

    return () => {
      active = false;
    };
  }, [result?.customer_id, isPersonalized]);

  // Build categories from the current recommendations
  const categories = [
    "All",
    ...new Set(
      (result?.recommendations ?? [])
        .map((article) => article.product_group)
        .filter((group): group is string => Boolean(group))
    ),
  ];

  // Filter recommendations by category and search text
  const filteredRecommendations = (result?.recommendations ?? []).filter(
    (article) => {
      const matchesCategory =
        selectedCategory === "All" ||
        article.product_group === selectedCategory;

      const query = searchQuery.trim().toLowerCase();

      const matchesSearch =
        !query ||
        article.product_name.toLowerCase().includes(query) ||
        (article.product_type ?? "").toLowerCase().includes(query) ||
        (article.colour ?? "").toLowerCase().includes(query);

      return matchesCategory && matchesSearch;
    }
  );

  // Request recommendations from the FastAPI backend
  async function handleRecommend() {
    if (loading) return;

    const id = customerId.trim();

    if (!id) {
      setError("Please enter a customer ID.");
      return;
    }

    setLoading(true);
    setError("");
    setActiveTab("recommendations");
    setPurchaseHistory([]);
    setHistoryError("");
    setHistoryLoading(false);
    setResult(null);
    setSelectedProduct(null);
    setSelectedCategory("All");
    setSearchQuery("");

    try {
      const data = await getRecommendations(id, 20);
      setResult(data);
    } catch {
      setError(
        "Could not load recommendations. Please check that FastAPI is running."
      );
    } finally {
      setLoading(false);
    }
  }

  function clearFilters() {
    setSearchQuery("");
    setSelectedCategory("All");
  }

  return (
    <main className="min-h-screen bg-[#f7f7f5] text-[#202020]">
      {/* Header */}
      <header className="border-b border-gray-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-5">
          <div>
            <h1 className="text-3xl font-black tracking-tight text-red-700">
              H&amp;M
            </h1>
            <p className="text-xs tracking-widest text-gray-500">
              FASHION RECOMMENDER
            </p>
          </div>

          <span className="rounded-full bg-gray-100 px-4 py-2 text-xs font-medium">
            AI-Powered Recommendations
          </span>
        </div>
      </header>

      {/* Customer recommendation search */}
      <section className="bg-[#eae6df] px-6 py-16 text-center">
        <p className="mb-3 text-sm font-semibold uppercase tracking-[0.3em] text-red-700">
          Discover Your Style
        </p>

        <h2 className="mx-auto max-w-3xl text-4xl font-semibold tracking-tight md:text-5xl">
          Fashion recommendations made for you.
        </h2>

        <p className="mx-auto mt-5 max-w-xl text-gray-600">
          Explore clothing and accessories selected using our hybrid AI
          recommendation system.
        </p>

        <div className="mx-auto mt-9 flex max-w-2xl flex-col gap-3 sm:flex-row">
          <input
            type="text"
            value={customerId}
            onChange={(event) => setCustomerId(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                handleRecommend();
              }
            }}
            placeholder="Enter customer ID"
            aria-label="Customer ID"
            className="min-w-0 flex-1 rounded-lg border border-gray-300 bg-white px-5 py-4 text-sm outline-none focus:border-red-700"
          />

          <button
            type="button"
            onClick={handleRecommend}
            disabled={loading}
            className="rounded-lg bg-red-700 px-8 py-4 text-sm font-semibold text-white transition hover:bg-red-800 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {loading ? "Finding your style..." : "Get Recommendations"}
          </button>
        </div>

        <p className="mt-3 text-xs text-gray-500">
          A sample customer ID is prefilled for demonstration.
        </p>
      </section>

      {/* Customer navigation */}
      {isPersonalized && (
          <nav
            aria-label="Customer navigation"
            className="border-b border-gray-200 bg-white"
          >
            <div className="mx-auto flex max-w-7xl gap-8 px-6">
              <button
                type="button"
                onClick={() => setActiveTab("recommendations")}
                aria-pressed={activeTab === "recommendations"}
                className={`border-b-2 px-2 py-5 text-sm font-semibold transition ${
                  activeTab === "recommendations"
                    ? "border-red-700 text-red-700"
                    : "border-transparent text-gray-500 hover:text-red-700"
                }`}
              >
                For You
              </button>

              <button
                type="button"
                onClick={() => setActiveTab("history")}
                aria-pressed={activeTab === "history"}
                className={`border-b-2 px-2 py-5 text-sm font-semibold transition ${
                  activeTab === "history"
                    ? "border-red-700 text-red-700"
                    : "border-transparent text-gray-500 hover:text-red-700"
                }`}
              >
                Purchase History
              </button>
            </div>
          </nav>
        )}

      {/* Purchase history */}
      {activeTab === "history" && result && isPersonalized && (
        <section className="mx-auto max-w-7xl px-6 py-12">
          <p className="mb-2 text-sm font-medium uppercase tracking-widest text-red-700">
            Your Fashion Journey
          </p>

          <h3 className="text-3xl font-semibold">
            My Purchase History
          </h3>

          <p className="mt-3 text-sm text-gray-500">
            Rediscover your previous purchases and explore similar products
            selected using our AI recommendation system.
          </p>

          {historyLoading && (
            <p role="status" className="py-20 text-center text-gray-500">
              Loading your purchase history...
            </p>
          )}

          {!historyLoading && historyError && (
            <p role="alert" className="my-6 rounded-lg border border-red-200 bg-red-50 p-4 text-red-700">
              {historyError}
            </p>
          )}

          {!historyLoading && !historyError && purchaseHistory.length === 0 && (
            <div className="py-20 text-center">
              <h4 className="text-xl font-semibold">
                No purchase history available
              </h4>
              <p className="mt-3 text-sm text-gray-500">
                No previous purchases were found for this customer.
              </p>
            </div>
          )}

          {!historyLoading && !historyError && purchaseHistory.length > 0 && (
            <>
              <p className="mb-8 mt-4 text-sm text-gray-500">
                Showing {purchaseHistory.length} recent purchase records
              </p>

              <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-4">
                {purchaseHistory.map((article, index) => (
                  <article
                    key={`${article.article_id}-${article.interaction_date}-${index}`}
                    role="button"
                    tabIndex={0}
                    onClick={() => openProduct(article)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        openProduct(article);
                      }
                    }}
                    aria-label={`View details for ${article.product_name}`}
                    className="cursor-pointer overflow-hidden rounded-xl border border-gray-100 bg-white shadow-sm transition hover:-translate-y-1 hover:shadow-lg focus:outline-none focus:ring-2 focus:ring-red-700"
                  >
                    <div className="relative flex aspect-[3/4] items-center justify-center bg-[#e9e7e2]">
                      {article.image_url ? (
                        <img
                          src={article.image_url}
                          alt={article.product_name}
                          className="h-full w-full object-cover"
                          loading="lazy"
                        />
                      ) : (
                        <span className="text-5xl text-gray-400">
                          Fashion
                        </span>
                      )}

                      <span className="absolute left-3 top-3 rounded-full bg-white px-3 py-1 text-xs font-semibold text-gray-700 shadow-sm">
                        Purchased
                      </span>
                    </div>

                    <div className="p-5">
                      <p className="mb-2 text-xs uppercase tracking-wider text-gray-500">
                        {article.product_type || "Clothing"}
                      </p>

                      <h4 className="text-base font-semibold">
                        {article.product_name}
                      </h4>

                      <p className="mt-2 text-sm text-gray-500">
                        {article.colour || "Colour not specified"}
                      </p>

                      <div className="mt-4 border-t border-gray-100 pt-4">
                        <p className="text-xs text-gray-500">
                          Purchase date
                        </p>

                        <p className="mt-1 text-sm font-medium">
                          {article.interaction_date}
                        </p>
                      </div>

                      <p className="mt-3 text-xs text-gray-400">
                        Article #{article.article_id}
                      </p>

                      <p className="mt-4 text-sm font-semibold text-red-700">
                        Explore similar products
                      </p>
                    </div>
                  </article>
                ))}
              </div>
            </>
          )}
        </section>
      )}

      {/* Recommendation results */}
      <section hidden={activeTab !== "recommendations"} className="mx-auto max-w-7xl px-6 py-12">
        {error && (
          <div
            role="alert"
            className="mb-6 rounded-lg border border-red-200 bg-red-50 p-4 text-red-700"
          >
            {error}
          </div>
        )}

        {!result && !loading && !error && (
          <div className="py-20 text-center">
            <div className="mb-4 text-5xl">&#10022;</div>

            <h3 className="text-2xl font-semibold">
              Your style starts here
            </h3>

            <p className="mt-3 text-gray-500">
              Click Get Recommendations to explore personalized products.
            </p>
          </div>
        )}

        {loading && (
          <p className="py-20 text-center text-gray-500">
            Loading your recommendations...
          </p>
        )}

        {result && (
          <>
            {/* Recommendation heading */}
            <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
              <div>
                <p className="mb-2 text-sm font-medium uppercase tracking-widest text-red-700">
                  {isPersonalized ? "Curated For You" : "Trending Now"}
                </p>

                <h3 className="text-3xl font-semibold">
                  {result.recommendation_type === "popularity_fallback"
                    ? "Popular Products"
                    : "Recommended For You"}
                </h3>

                <p className="mt-2 text-sm text-gray-500">
                  {filteredRecommendations.length} products found
                </p>
              </div>

              <span className="rounded-full border border-gray-300 bg-white px-4 py-2 text-xs font-medium">
                {result.recommendation_type === "personalized_live" || 
                 result.recommendation_type === "hybrid"
                  ? "Two-Tower + LightGBM Recommendations"
                  : "Popular Products"}
              </span>
            </div>

            {result.recommendations.length > 0 ? (
              <>
                {/* Search recommended products */}
                <div className="mb-6">
                  <div className="relative max-w-md">
                    <input
                      type="search"
                      value={searchQuery}
                      onChange={(event) =>
                        setSearchQuery(event.target.value)
                      }
                      placeholder="Search products by name, type or colour..."
                      aria-label="Search recommended products"
                      className="w-full rounded-lg border border-gray-300 bg-white px-5 py-3 pr-12 text-sm text-gray-900 outline-none transition focus:border-red-700"
                    />

                    <span className="pointer-events-none absolute right-4 top-1/2 -translate-y-1/2 text-gray-400">
                      &#8981;
                    </span>
                  </div>
                </div>

                {/* Category filters */}
                <div className="mb-8 flex flex-wrap gap-3">
                  {categories.map((category) => (
                    <button
                      key={category}
                      type="button"
                      onClick={() => setSelectedCategory(category)}
                      aria-pressed={selectedCategory === category}
                      className={`rounded-full border px-5 py-2 text-sm font-medium transition ${
                        selectedCategory === category
                          ? "border-red-700 bg-red-700 text-white"
                          : "border-gray-300 bg-white text-gray-700 hover:border-red-700"
                      }`}
                    >
                      {category}
                    </button>
                  ))}
                </div>

                {/* Product cards */}
                {filteredRecommendations.length > 0 ? (
                  <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-4">
                    {filteredRecommendations.map((article: Article) => (
                      <article
                        key={article.article_id}
                        role="button"
                        tabIndex={0}
                        onClick={() => openProduct(article)}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" || event.key === " ") {
                            event.preventDefault();
                            openProduct(article);
                          }
                        }}
                        aria-label={`View details for ${article.product_name}`}
                        className="cursor-pointer overflow-hidden rounded-xl border border-gray-100 bg-white shadow-sm transition hover:-translate-y-1 hover:shadow-lg focus:outline-none focus:ring-2 focus:ring-red-700"
                      >
                        <div className="flex aspect-[3/4] items-center justify-center bg-[#e9e7e2]">
                          {article.image_url ? (
                            <img
                              src={article.image_url}
                              alt={article.product_name}
                              className="h-full w-full object-cover"
                            />
                          ) : (
                            <div className="px-6 text-center">
                              <div className="mb-3 text-5xl text-gray-400">
                                &#10022;
                              </div>

                              <p className="text-xs uppercase tracking-widest text-gray-500">
                                {article.product_group || "Fashion"}
                              </p>
                            </div>
                          )}
                        </div>

                        <div className="p-5">
                          <p className="mb-2 text-xs uppercase tracking-wider text-gray-500">
                            {article.product_type || "Clothing"}
                          </p>

                          <h4 className="text-base font-semibold">
                            {article.product_name}
                          </h4>

                          <p className="mt-2 text-sm text-gray-500">
                            {article.colour || "Colour not specified"}
                          </p>

                          <p className="mt-4 text-xs text-gray-400">
                            Article #{article.article_id}
                          </p>
                        </div>
                      </article>
                    ))}
                  </div>
                ) : (
                  /* Empty filtered results */
                  <div className="py-16 text-center">
                    <h3 className="text-xl font-semibold text-gray-900">
                      No matching products found
                    </h3>

                    <p className="mt-3 text-sm text-gray-500">
                      Try another search term or choose a different category.
                    </p>

                    <button
                      type="button"
                      onClick={clearFilters}
                      className="mt-6 rounded-lg bg-red-700 px-6 py-3 text-sm font-medium text-white hover:bg-red-800"
                    >
                      Clear Filters
                    </button>
                  </div>
                )}
              </>
            ) : (
              /* Empty API recommendations */
              <div className="py-16 text-center">
                <h3 className="text-xl font-semibold">
                  No recommendations available
                </h3>

                <p className="mt-3 text-sm text-gray-500">
                  No products were returned for this customer.
                </p>
              </div>
            )}
          </>
        )}
      </section>

      
      {/* Homepage Because You Liked section */}
      {activeTab === "recommendations" &&
        result &&
        isPersonalized &&
        !loading &&
        !homeLikedLoading &&
        homeLikedCustomer === result.customer_id &&
        homeLikedAnchor &&
        homeLikedProducts.length > 0 && (
          <section
            aria-label="Because you liked"
            className="mx-auto max-w-7xl border-t border-gray-200 px-6 py-12"
          >
            <p className="mb-2 text-sm font-semibold uppercase tracking-widest text-red-700">
              Inspired By Your Purchases
            </p>

            <h3 className="text-3xl font-semibold">
              Because You Liked {homeLikedAnchor.product_name}
            </h3>

            <p className="mt-3 text-sm text-gray-500">
              Based on your purchase on {homeLikedAnchor.interaction_date}.
              Discover similar products selected using learned item embeddings
              and your customer preferences.
            </p>

            <div className="mt-5 flex items-center gap-4 rounded-xl border border-gray-200 bg-white p-4">
              {homeLikedAnchor.image_url && (
                <img
                  src={homeLikedAnchor.image_url}
                  alt={homeLikedAnchor.product_name}
                  className="h-24 w-20 rounded-lg object-cover"
                />
              )}

              <div>
                <p className="text-xs font-semibold uppercase text-red-700">
                  Previously Purchased
                </p>
                <h4 className="mt-1 font-semibold">
                  {homeLikedAnchor.product_name}
                </h4>
                <p className="mt-1 text-sm text-gray-500">
                  {homeLikedAnchor.product_type}
                </p>
              </div>
            </div>

            <p className="mt-6 text-xs font-medium text-gray-500">
              Model: Two-Tower Embedding Similarity + Customer Preference
            </p>

            <div className="mt-4 flex gap-5 overflow-x-auto pb-5">
              {homeLikedProducts.map((product) => (
                <button
                  key={product.article_id}
                  type="button"
                  onClick={() => openProduct(product)}
                  className="w-52 shrink-0 overflow-hidden rounded-xl border border-gray-200 bg-white text-left shadow-sm transition hover:shadow-lg"
                >
                  <div className="flex aspect-[3/4] items-center justify-center bg-[#e9e7e2]">
                    {product.image_url ? (
                      <img
                        src={product.image_url}
                        alt={product.product_name}
                        className="h-full w-full object-cover"
                        loading="lazy"
                      />
                    ) : (
                      <span className="text-gray-400">Fashion</span>
                    )}
                  </div>

                  <div className="p-4">
                    <p className="text-xs uppercase text-gray-500">
                      {product.product_type || "Fashion"}
                    </p>

                    <h4 className="mt-2 text-sm font-semibold">
                      {product.product_name}
                    </h4>

                    <p className="mt-2 text-xs text-gray-500">
                      {product.colour || "Colour not specified"}
                    </p>

                    <p className="mt-3 text-xs font-medium text-red-700">
                      Ranking score: {product.final_score.toFixed(3)}
                    </p>
                  </div>
                </button>
              ))}
            </div>
          </section>
        )}

      {/* Product details popup */}
      {selectedProduct && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
          onClick={closeProduct}
        >
          <div
            ref={dialogRef}
            role="dialog"
            aria-modal="true"
            aria-label={`Details for ${selectedProduct.product_name}`}
            className="relative max-h-[90dvh] w-full max-w-3xl overflow-y-auto overscroll-contain rounded-2xl bg-white shadow-2xl"
            onClick={(event) => event.stopPropagation()}
          >
            {/* Close button */}
            <button
              ref={closeButtonRef}
              type="button"
              onClick={closeProduct}
              aria-label="Close product details"
              className="absolute right-4 top-4 z-10 flex h-10 w-10 items-center justify-center rounded-full bg-white text-2xl shadow-md hover:bg-gray-100"
            >
              &#215;
            </button>

            <div className="grid grid-cols-1 md:grid-cols-2">
              {/* Product image */}
              <div className="flex h-64 items-center justify-center bg-[#e9e7e2] md:h-auto md:min-h-80">
                {selectedProduct.image_url ? (
                  <img
                    src={selectedProduct.image_url}
                    alt={selectedProduct.product_name}
                    className="h-full max-h-64 w-full object-contain md:max-h-[70vh]"
                  />
                ) : (
                  <span className="text-6xl text-gray-400">&#10022;</span>
                )}
              </div>

              {/* Product information */}
              <div className="flex flex-col justify-center p-8">
                <p className="mb-3 text-xs font-semibold uppercase tracking-widest text-red-700">
                  H&amp;M Collection
                </p>

                <h2 className="mb-5 text-3xl font-semibold">
                  {selectedProduct.product_name}
                </h2>

                <div className="space-y-4 text-sm">
                  <div>
                    <p className="text-gray-500">Product Type</p>
                    <p className="font-medium">
                      {selectedProduct.product_type || "Not specified"}
                    </p>
                  </div>

                  <div>
                    <p className="text-gray-500">Category</p>
                    <p className="font-medium">
                      {selectedProduct.product_group || "Not specified"}
                    </p>
                  </div>

                  <div>
                    <p className="text-gray-500">Colour</p>
                    <p className="font-medium">
                      {selectedProduct.colour || "Not specified"}
                    </p>
                  </div>

                  <div>
                    <p className="text-gray-500">Article ID</p>
                    <p className="font-mono text-xs">
                      {selectedProduct.article_id}
                    </p>
                  </div>
                </div>

                <p className="mt-8 border-t border-gray-200 pt-4 text-xs text-gray-500">
                  Product information from the H&amp;M dataset.
                </p>
              </div>
            </div>

            {/* Category-aware similar products */}
            <section className="border-t border-gray-200 px-6 py-8" aria-label="Similar products">
              <p className="mb-2 text-xs font-semibold uppercase tracking-widest text-red-700">
                Discover More
              </p>
              <h3 className="text-2xl font-semibold">You May Also Like</h3>
              <p className="mt-2 text-sm text-gray-500">
                Products of the same type, ranked by AI embedding similarity.
              </p>

              {similarLoading && (
                <p className="py-6 text-sm text-gray-500" role="status">
                  Finding similar products...
                </p>
              )}

              {!similarLoading && similarError && (
                <p role="alert" className="py-4 text-sm text-red-700">
                  {similarError}
                </p>
              )}

              {!similarLoading && !similarError && similarProducts.length === 0 && (
                <p className="py-4 text-sm text-gray-500">
                  No similar products available for this article.
                </p>
              )}

              {!similarLoading && !similarError && similarProducts.length > 0 && (
                <div className="mt-6 grid grid-cols-2 gap-4 md:grid-cols-3">
                  {similarProducts.map((product) => (
                    <article
                      key={product.article_id}
                      className="overflow-hidden rounded-xl border border-gray-200 bg-white"
                    >
                      <div className="mb-3 flex aspect-[4/3] items-center justify-center overflow-hidden rounded-lg bg-[#e9e7e2]">
                        {product.image_url ? (
                          <img
                            src={product.image_url}
                            alt={product.product_name || product.prod_name}
                            className="h-full w-full object-contain"
                            loading="lazy"
                          />
                        ) : (
                          <span className="text-3xl text-gray-400">&#10022;</span>
                        )}
                      </div>
                      <div className="p-4">
                        <p className="mb-1 text-xs uppercase tracking-wider text-gray-500">
                          {product.product_type_name}
                        </p>
                        <h4 className="text-sm font-semibold">{product.prod_name}</h4>
                        <p className="mt-1 text-xs text-gray-500">
                          {product.colour_group_name || "Colour not specified"}
                        </p>
                        <p className="mt-3 text-xs font-medium text-red-700">
                          Cosine similarity: {product.similarity_score.toFixed(3)}
                        </p>
                        <p className="mt-1 text-xs text-gray-400">
                          Article #{product.article_id}
                        </p>
                      </div>
                    </article>
                  ))}
                </div>
              )}
            </section>

            {/* Personalized recommendations for the selected product */}
            {isPersonalized && (
            <section
              className="border-t border-gray-200 px-6 py-8"
              aria-label="Because you liked this product"
            >
              <p className="mb-2 text-xs font-semibold uppercase tracking-widest text-red-700">
                Personalized For You
              </p>
              <h3 className="text-2xl font-semibold">
                Because You Liked This Product
              </h3>
              <p className="mt-2 text-sm text-gray-500">
                Products ranked using both similarity to this item and your customer preferences.
              </p>

              {likedLoading && (
                <p className="py-6 text-sm text-gray-500" role="status">
                  Finding personalized recommendations...
                </p>
              )}

              {!likedLoading && likedError && (
                <p role="alert" className="py-4 text-sm text-red-700">
                  {likedError}
                </p>
              )}

              {!likedLoading && !likedError && likedProducts.length === 0 && (
                <p className="py-4 text-sm text-gray-500">
                  No personalized recommendations available for this product.
                </p>
              )}

              {!likedLoading && !likedError && likedProducts.length > 0 && (
                <div className="mt-6 grid grid-cols-2 gap-4 md:grid-cols-3">
                  {likedProducts.map((product) => (
                    <article
                      key={product.article_id}
                      className="overflow-hidden rounded-xl border border-gray-200 bg-white"
                    >
                      <div className="flex aspect-[4/3] items-center justify-center overflow-hidden bg-[#e9e7e2]">
                        {product.image_url ? (
                          <img
                            src={product.image_url}
                            alt={product.product_name}
                            className="h-full w-full object-contain"
                            loading="lazy"
                          />
                        ) : (
                          <span className="text-3xl text-gray-400">&#10022;</span>
                        )}
                      </div>
                      <div className="p-4">
                        <p className="mb-1 text-xs uppercase tracking-wider text-gray-500">
                          {product.product_type || "Fashion"}
                        </p>
                        <h4 className="text-sm font-semibold">
                          {product.product_name}
                        </h4>
                        <p className="mt-2 text-xs text-gray-500">
                          {product.colour || "Colour not specified"}
                        </p>
                        <p className="mt-3 text-xs font-medium text-red-700">
                          Ranking score: {product.final_score.toFixed(3)}
                        </p>
                        <p className="mt-1 text-xs text-gray-400">
                          Article #{product.article_id}
                        </p>
                      </div>
                    </article>
                  ))}
                </div>
              )}
            </section>
            )}
          </div>
        </div>
      )}


      {/* Footer */}
      <footer className="border-t border-gray-200 py-8 text-center text-xs text-gray-500">
        H&amp;M Fashion Recommender &#183; Academic AI Project
      </footer>
    </main>
  );
}

