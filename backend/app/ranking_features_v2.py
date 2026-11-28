"""Customer-product cross-features for LightGBM v2."""

import pandas as pd


CROSS_FEATURE_COLUMNS = [
    "category_affinity",
    "product_type_affinity",
    "colour_affinity",
    "price_difference",
    "price_ratio",
    "previously_purchased",
]


def build_cross_features(
    candidates: pd.DataFrame,
    customer_stats: pd.DataFrame,
    article_stats: pd.DataFrame,
    category_counts: pd.DataFrame,
    product_type_counts: pd.DataFrame,
    colour_counts: pd.DataFrame,
    purchase_pairs: pd.DataFrame,
) -> pd.DataFrame:
    """Build cross-features using training-period history only."""

    result = candidates.copy()

    result["customer_id"] = result["customer_id"].astype(str)
    result["article_id"] = result["article_id"].astype(str).str.zfill(10)

    result = result.merge(
        customer_stats[
            ["customer_id", "customer_purchase_count", "customer_avg_price"]
        ],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    result = result.merge(
        article_stats[
            ["article_id", "article_avg_price",
             "index_group_name", "product_type_no", "colour_group_code"]
        ],
        on="article_id",
        how="left",
        validate="many_to_one",
    )

    preference_specs = [
        (
            category_counts,
            ["customer_id", "index_group_name"],
            "category_count",
            "category_affinity",
        ),
        (
            product_type_counts,
            ["customer_id", "product_type_no"],
            "product_type_count",
            "product_type_affinity",
        ),
        (
            colour_counts,
            ["customer_id", "colour_group_code"],
            "colour_count",
            "colour_affinity",
        ),
    ]

    for counts, keys, count_column, feature_name in preference_specs:
        result = result.merge(
            counts[keys + [count_column]],
            on=keys,
            how="left",
            validate="many_to_one",
        )

        result[feature_name] = (
            result[count_column].fillna(0)
            / result["customer_purchase_count"].replace(0, float("nan"))
        ).fillna(0)

        result = result.drop(columns=[count_column])

    result["price_difference"] = (
        result["article_avg_price"] - result["customer_avg_price"]
    )

    result["price_ratio"] = (
        result["article_avg_price"]
        / result["customer_avg_price"].replace(0, float("nan"))
    )

    purchased = purchase_pairs[["customer_id", "article_id"]].drop_duplicates()
    purchased = purchased.assign(previously_purchased=1)

    result = result.merge(
        purchased,
        on=["customer_id", "article_id"],
        how="left",
        validate="many_to_one",
    )

    result["previously_purchased"] = (
        result["previously_purchased"].fillna(0).astype("int8")
    )

    return result
