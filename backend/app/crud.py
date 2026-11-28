from psycopg.rows import dict_row

from .database import get_connection


def get_customer_history(customer_id: str, limit: int = 20):
    """Return a customer's most recent purchased products."""

    with get_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT
                    i.article_id,
                    a.product_name,
                    a.product_type,
                    a.product_group,
                    a.colour,
                    a.image_url,
                    i.interaction_date,
                    i.price
                FROM interactions AS i
                JOIN articles AS a
                    ON i.article_id = a.article_id
                WHERE i.customer_id = %s
                ORDER BY i.interaction_date DESC, i.interaction_id DESC
                LIMIT %s
                """,
                (customer_id, limit),
            )

            return cursor.fetchall()


def get_article_by_id(article_id: str):
    """Return metadata for a single article."""

    with get_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT
                    article_id,
                    product_name,
                    product_type,
                    product_group,
                    colour,
                    image_url
                FROM articles
                WHERE article_id = %s
                """,
                (article_id.zfill(10),),
            )

            return cursor.fetchone()


def get_articles_by_ids(article_ids: list[str]):
    if not article_ids:
        return {}

    normalized_ids = [
        article_id.zfill(10)
        for article_id in article_ids
    ]

    with get_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT article_id,
                       product_name,
                       product_type,
                       product_group,
                       colour,
                       image_url
                FROM articles
                WHERE article_id = ANY(%s)
                """,
                (normalized_ids,)
            )

            articles = cursor.fetchall()

    return {
        article["article_id"]: article
        for article in articles
    }

