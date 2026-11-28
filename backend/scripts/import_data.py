import csv
import sys
from pathlib import Path

from psycopg import sql

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "backend"))

from app.database import get_connection

ARTICLES_CSV = PROJECT_DIR / "data" / "processed" / "articles_cleaned.csv"


def import_articles():
    print("Importing articles into PostgreSQL...")

    with get_connection() as conn:
        with conn.cursor() as cursor:
            with ARTICLES_CSV.open(
                "r", encoding="utf-8-sig", newline=""
            ) as file:
                reader = csv.DictReader(file)
                batch = []
                total = 0

                for row in reader:
                    article_id = row["article_id"].zfill(10)

                    image_path = (
                        PROJECT_DIR
                        / "frontend"
                        / "public"
                        / "products"
                        / article_id[:3]
                        / f"{article_id}.jpg"
                    )

                    image_url = (
                        f"http://localhost:3000/products/"
                        f"{article_id[:3]}/{article_id}.jpg"
                        if image_path.is_file()
                        else None
                    )

                    batch.append(
                        (
                            article_id,
                            row["prod_name"],
                            row["product_type_name"],
                            row["product_group_name"],
                            row["colour_group_name"],
                            image_url,
                        )
                    )

                    if len(batch) >= 1000:
                        cursor.executemany(
                            """
                            INSERT INTO articles (
                                article_id,
                                product_name,
                                product_type,
                                product_group,
                                colour,
                                image_url
                            )
                            VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT (article_id) DO NOTHING
                            """,
                            batch,
                        )
                        total += len(batch)
                        batch.clear()

                if batch:
                    cursor.executemany(
                        """
                        INSERT INTO articles (
                            article_id,
                            product_name,
                            product_type,
                            product_group,
                            colour,
                            image_url
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (article_id) DO NOTHING
                        """,
                        batch,
                    )
                    total += len(batch)

        conn.commit()

    print(f"Processed {total:,} articles successfully.")


def import_customers():
    print("Importing customers into PostgreSQL...")

    train_csv = PROJECT_DIR / "data" / "processed" / "train.csv"
    unique_customers = set()

    with train_csv.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            unique_customers.add(row["customer_id"])

    print(f"Found {len(unique_customers):,} unique customers.")

    with get_connection() as conn:
        with conn.cursor() as cursor:
            customer_ids = list(unique_customers)

            for start in range(0, len(customer_ids), 5000):
                batch = [
                    (customer_id,)
                    for customer_id in customer_ids[start:start + 5000]
                ]

                cursor.executemany(
                    """
                    INSERT INTO customers (customer_id)
                    VALUES (%s)
                    ON CONFLICT (customer_id) DO NOTHING
                    """,
                    batch,
                )

        conn.commit()

    print("Customers imported successfully.")


def import_interactions():
    print("Importing purchase interactions into PostgreSQL...")

    train_csv = PROJECT_DIR / "data" / "processed" / "train.csv"
    total = 0

    with get_connection() as conn:
        with conn.cursor() as cursor:
            with train_csv.open(
                "r", encoding="utf-8-sig", newline=""
            ) as file:
                reader = csv.DictReader(file)

                with cursor.copy(
                    """
                    COPY interactions (
                        customer_id,
                        article_id,
                        interaction_date,
                        price
                    )
                    FROM STDIN
                    """
                ) as copy:
                    for row in reader:
                        copy.write_row(
                            (
                                row["customer_id"],
                                row["article_id"].zfill(10),
                                row["t_dat"],
                                row["price"],
                            )
                        )
                        total += 1

                        if total % 500000 == 0:
                            print(f"Processed {total:,} interactions...")

        conn.commit()

    print(f"Successfully imported {total:,} interactions.")


if __name__ == "__main__":
    # import_articles()
    # import_customers()
    import_interactions()
