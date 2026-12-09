import pandera.errors as pa_errors
import polars as pl
import pytest

from src.validate import validate_data


def _valid_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "order_item_id": [1, 2],
            "sale_price": [49.99, 120.0],
            "is_returned": [0, 1],
            "order_total_items": [1, 3],
            "user_age": [29, None],
            "discount_rate": [0.15, None],
            "user_past_orders_count": [0, 5],
        }
    )


def test_validate_data_passes_valid_dataframe():
    df = _valid_df()
    result = validate_data(df)
    assert result.height == 2


def test_validate_data_fails_negative_sale_price():
    df = _valid_df().with_columns(pl.lit(-5.0).alias("sale_price"))
    with pytest.raises(pa_errors.SchemaError):
        validate_data(df)


def test_validate_data_fails_invalid_target():
    df = _valid_df().with_columns(pl.lit(2).alias("is_returned"))
    with pytest.raises(pa_errors.SchemaError):
        validate_data(df)


def test_validate_data_fails_duplicate_order_item_id():
    df = _valid_df().with_columns(pl.lit(1).alias("order_item_id"))
    with pytest.raises(pa_errors.SchemaError):
        validate_data(df)
