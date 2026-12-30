from pathlib import Path

import pandera.polars as pa
import polars as pl

RAW_DATA_PATH = Path("data/raw/thelook_orders.parquet")

order_schema = pa.DataFrameSchema(
    {
        "order_item_id": pa.Column(int, nullable=False, unique=True),
        "sale_price": pa.Column(float, checks=pa.Check.ge(0.0), nullable=False),
        "is_returned": pa.Column(int, checks=pa.Check.isin([0, 1]), nullable=False),
        "order_total_items": pa.Column(int, checks=pa.Check.ge(1), nullable=False),
        "user_age": pa.Column(int, checks=pa.Check.in_range(10, 110), nullable=True),
        "discount_rate": pa.Column(float, checks=pa.Check.in_range(-0.1, 1.0), nullable=True),
        "user_past_orders_count": pa.Column(int, checks=pa.Check.ge(0), nullable=False),
    },
    strict=False,
)


def validate_data(df: pl.DataFrame) -> pl.DataFrame:
    validated_df = order_schema.validate(df)
    print("Data validation passed successfully!")
    return validated_df


if __name__ == "__main__":
    raw_df = pl.read_parquet(RAW_DATA_PATH)
    validate_data(raw_df)