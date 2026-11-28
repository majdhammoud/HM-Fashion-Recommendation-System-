import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.database import get_connection

csv_path = ROOT / "data" / "processed" / "customers_cleaned.csv"

with get_connection() as conn:
    with conn.cursor() as cursor:
        cursor.execute("""
            CREATE TEMP TABLE customer_age_import (
                customer_id VARCHAR(64),
                age DOUBLE PRECISION
            ) ON COMMIT DROP
        """)

        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)

            with cursor.copy("""
                COPY customer_age_import (customer_id, age)
                FROM STDIN
            """) as copy:
                for row in reader:
                    age = row["age"].strip()

                    copy.write_row((
                        row["customer_id"],
                        float(age) if age else None
                    ))

        cursor.execute("""
            UPDATE customers AS c
            SET age = s.age
            FROM customer_age_import AS s
            WHERE c.customer_id = s.customer_id
        """)

        print("Customers updated:", cursor.rowcount)

        cursor.execute("""
            SELECT COUNT(*)
            FROM customers
            WHERE age IS NOT NULL
        """)

        print("Customers with age:", cursor.fetchone()[0])

    conn.commit()

print("Customer age import completed successfully!")
