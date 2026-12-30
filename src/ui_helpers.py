from io import StringIO
from typing import Any

import pandas as pd

BASE_RETURN_RATE = 0.2858
MAX_BATCH_SIZE = 500

REQUIRED_FEATURE_COLUMNS = [
    "sale_price",
    "order_total_items",
    "user_age",
    "product_retail_price",
    "discount_rate",
    "order_hour",
    "order_dayofweek",
    "user_past_orders_count",
    "user_gender",
    "user_country",
    "user_traffic_source",
    "product_category",
    "product_department",
]

SAMPLE_ORDERS: list[dict[str, Any]] = [
    {
        "sale_price": 49.99,
        "order_total_items": 2,
        "user_age": 29,
        "product_retail_price": 60.0,
        "discount_rate": 0.1668,
        "order_hour": 14,
        "order_dayofweek": 3,
        "user_past_orders_count": 4,
        "user_gender": "F",
        "user_country": "United States",
        "user_traffic_source": "Search",
        "product_category": "Jeans",
        "product_department": "Women",
    },
    {
        "sale_price": 120.0,
        "order_total_items": 4,
        "user_age": 22,
        "product_retail_price": 150.0,
        "discount_rate": 0.2,
        "order_hour": 21,
        "order_dayofweek": 6,
        "user_past_orders_count": 0,
        "user_gender": "M",
        "user_country": "Brazil",
        "user_traffic_source": "Display",
        "product_category": "Outerwear & Coats",
        "product_department": "Men",
    },
    {
        "sale_price": 24.5,
        "order_total_items": 1,
        "user_age": 41,
        "product_retail_price": 24.5,
        "discount_rate": 0.0,
        "order_hour": 10,
        "order_dayofweek": 2,
        "user_past_orders_count": 7,
        "user_gender": "F",
        "user_country": "United Kingdom",
        "user_traffic_source": "Organic",
        "product_category": "Tops & Tees",
        "product_department": "Women",
    },
]


def classify_risk(
    probability: float,
    base_rate: float = BASE_RETURN_RATE,
) -> tuple[str, str]:
    """Map return probability to a business risk tier and recommended checkout action."""
    if probability >= base_rate + 0.05:
        return (
            "High",
            "Show interactive size/fit guide, require order confirmation, or restrict COD.",
        )
    if probability >= base_rate - 0.02:
        return (
            "Medium",
            "Display product fit reviews and standard return-policy reminder at checkout.",
        )
    return (
        "Low",
        "Proceed with standard frictionless checkout.",
    )


def prepare_batch_payload(
    df: pd.DataFrame,
    chunk_size: int = MAX_BATCH_SIZE,
) -> list[list[dict[str, Any]]]:
    """Validate required columns and split a DataFrame into API-ready batch chunks."""
    missing = [col for col in REQUIRED_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("Uploaded CSV contains no rows.")

    subset = df[REQUIRED_FEATURE_COLUMNS].copy()
    records: list[dict[str, Any]] = []
    for row in subset.to_dict(orient="records"):
        age = row["user_age"]
        row["user_age"] = None if pd.isna(age) else int(age)
        row["sale_price"] = float(row["sale_price"])
        row["product_retail_price"] = float(row["product_retail_price"])
        row["discount_rate"] = float(row["discount_rate"])
        row["order_total_items"] = int(row["order_total_items"])
        row["order_hour"] = int(row["order_hour"])
        row["order_dayofweek"] = int(row["order_dayofweek"])
        row["user_past_orders_count"] = int(row["user_past_orders_count"])
        row["user_gender"] = str(row["user_gender"])
        row["user_country"] = str(row["user_country"])
        row["user_traffic_source"] = str(row["user_traffic_source"])
        row["product_category"] = str(row["product_category"])
        row["product_department"] = str(row["product_department"])
        records.append(row)

    return [records[i : i + chunk_size] for i in range(0, len(records), chunk_size)]


def build_sample_csv() -> str:
    """Return a sample CSV string matching the 13 checkout features."""
    buffer = StringIO()
    pd.DataFrame(SAMPLE_ORDERS).to_csv(buffer, index=False)
    return buffer.getvalue()
