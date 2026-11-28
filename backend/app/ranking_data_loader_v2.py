"""Batch PostgreSQL data loader for LightGBM v2."""

import pandas as pd

from .database import get_connection


def load_ranking_features(
    customer_ids,
    article_ids,
    include_simulated=False,
):
    """Load historical and optionally recent customer features."""

    customer_ids = list(dict.fromkeys(str(x) for x in customer_ids))
    article_ids = list(dict.fromkeys(str(x).zfill(10) for x in article_ids))

    if not customer_ids or not article_ids:
        raise ValueError("Customer and article lists must not be empty.")

    # Include recent purchases only during live inference.
    history_sql = """
        SELECT customer_id, article_id, price
        FROM interactions
        WHERE customer_id = ANY(%s)
    """

    history_params = (customer_ids,)

    if include_simulated:
        history_sql += """
            UNION ALL
            SELECT customer_id, article_id, price
            FROM simulated_interactions
            WHERE customer_id = ANY(%s)
        """

        history_params += (customer_ids,)

    history_cte = f"WITH customer_history AS ({history_sql})"

    # Preserve original customer statistics during training.
    if include_simulated:
        customer_stats_sql = history_cte + """
            SELECT customer_id,
                   COUNT(*) AS customer_purchase_count,
                   AVG(price) AS customer_avg_price
            FROM customer_history
            GROUP BY customer_id
        """
        customer_stats_params = history_params

    else:
        customer_stats_sql = """
            SELECT customer_id, customer_purchase_count,
                   customer_avg_price
            FROM customer_features
            WHERE customer_id = ANY(%s)
        """
        customer_stats_params = (customer_ids,)

    queries = {
        "customer_stats": (
            customer_stats_sql,
            customer_stats_params,
            [
                "customer_id",
                "customer_purchase_count",
                "customer_avg_price",
            ],
        ),

        "article_stats": (
            """
            SELECT a.article_id, af.article_avg_price,
                   a.index_group_name, a.product_type_no,
                   a.colour_group_code
            FROM articles a
            JOIN article_features af
                ON a.article_id = af.article_id
            WHERE a.article_id = ANY(%s)
            """,
            (article_ids,),
            [
                "article_id",
                "article_avg_price",
                "index_group_name",
                "product_type_no",
                "colour_group_code",
            ],
        ),

        "category_counts": (
            history_cte + """
            SELECT i.customer_id, a.index_group_name,
                   COUNT(*) AS category_count
            FROM customer_history i
            JOIN articles a ON i.article_id = a.article_id
            GROUP BY i.customer_id, a.index_group_name
            """,
            history_params,
            [
                "customer_id",
                "index_group_name",
                "category_count",
            ],
        ),

        "product_type_counts": (
            history_cte + """
            SELECT i.customer_id, a.product_type_no,
                   COUNT(*) AS product_type_count
            FROM customer_history i
            JOIN articles a ON i.article_id = a.article_id
            GROUP BY i.customer_id, a.product_type_no
            """,
            history_params,
            [
                "customer_id",
                "product_type_no",
                "product_type_count",
            ],
        ),

        "colour_counts": (
            history_cte + """
            SELECT i.customer_id, a.colour_group_code,
                   COUNT(*) AS colour_count
            FROM customer_history i
            JOIN articles a ON i.article_id = a.article_id
            GROUP BY i.customer_id, a.colour_group_code
            """,
            history_params,
            [
                "customer_id",
                "colour_group_code",
                "colour_count",
            ],
        ),

        "purchase_pairs": (
            history_cte + """
            SELECT DISTINCT customer_id, article_id
            FROM customer_history
            WHERE article_id = ANY(%s)
            """,
            history_params + (article_ids,),
            [
                "customer_id",
                "article_id",
            ],
        ),
    }

    results = {}

    with get_connection() as conn:
        with conn.cursor() as cur:
            for name, (sql, params, columns) in queries.items():
                cur.execute(sql, params)

                results[name] = pd.DataFrame(
                    cur.fetchall(),
                    columns=columns,
                )

    return results