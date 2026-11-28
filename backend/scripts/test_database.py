import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "backend"))

from app.crud import get_customer_history, get_article_by_id


CUSTOMER_ID = (
    "33107add0f51e74f63836f005ad841955de5655ef9b7558aec4661fbe615a366"
)


def main():
    print("Testing customer purchase history...")

    history = get_customer_history(CUSTOMER_ID, limit=5)

    print(f"Retrieved {len(history)} purchases.")

    for purchase in history:
        print(
            purchase["article_id"],
            "|",
            purchase["product_name"],
            "|",
            purchase["interaction_date"],
        )

    print("\nTesting article metadata...")

    article = get_article_by_id("0108775015")

    if article:
        print("Article ID:", article["article_id"])
        print("Product:", article["product_name"])
        print("Category:", article["product_group"])
        print("Colour:", article["colour"])
    else:
        print("Article not found.")


if __name__ == "__main__":
    main()
