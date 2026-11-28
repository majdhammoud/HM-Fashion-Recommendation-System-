import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.database import get_connection


csv_path = ROOT / "data" / "processed" / "articles_cleaned.csv"


def to_integer(value):
    value = value.strip()
    return int(value) if value else None


with get_connection() as conn:
    with conn.cursor() as cursor:
        cursor.execute("""
            CREATE TEMP TABLE article_features_import (
                article_id VARCHAR(20),
                index_group_name TEXT,
                product_type_no INTEGER,
                colour_group_code INTEGER
            ) ON COMMIT DROP
        """)

        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)

            with cursor.copy("""
                COPY article_features_import (
                    article_id,
                    index_group_name,
                    product_type_no,
                    colour_group_code
                ) FROM STDIN
            """) as copy:
                for row in reader:
                    copy.write_row((
                        row["article_id"].zfill(10),
                        row["index_group_name"] or None,
                        to_integer(row["product_type_no"]),
                        to_integer(row["colour_group_code"]),
                    ))

        cursor.execute("""
            UPDATE articles AS a
            SET
                index_group_name = s.index_group_name,
                product_type_no = s.product_type_no,
                colour_group_code = s.colour_group_code
            FROM article_features_import AS s
            WHERE a.article_id = s.article_id
        """)

        print("Articles updated:", cursor.rowcount)

        cursor.execute("""
            SELECT COUNT(*)
            FROM articles
            WHERE index_group_name IS NOT NULL
              AND product_type_no IS NOT NULL
              AND colour_group_code IS NOT NULL
        """)

        print("Articles with complete features:", cursor.fetchone()[0])

    conn.commit()

print("Article feature import completed successfully!")
