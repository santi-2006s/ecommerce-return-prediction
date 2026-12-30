from io import StringIO

import pandas as pd
import pytest

from src.ui_helpers import (
    REQUIRED_FEATURE_COLUMNS,
    build_sample_csv,
    classify_risk,
    prepare_batch_payload,
)


def test_classify_risk_tiers():
    low_tier, _ = classify_risk(0.20)
    med_tier, _ = classify_risk(0.29)
    high_tier, _ = classify_risk(0.40)

    assert low_tier == "Low"
    assert med_tier == "Medium"
    assert high_tier == "High"


def test_build_sample_csv_contains_all_required_columns():
    csv_text = build_sample_csv()
    df = pd.read_csv(StringIO(csv_text))
    assert list(df.columns) == REQUIRED_FEATURE_COLUMNS
    assert len(df) >= 1


def test_prepare_batch_payload_handles_null_age_and_chunking():
    df = pd.read_csv(StringIO(build_sample_csv()))
    df.loc[0, "user_age"] = None

    chunks = prepare_batch_payload(df, chunk_size=2)
    assert len(chunks) == 2
    assert len(chunks[0]) == 2
    assert len(chunks[1]) == 1
    assert chunks[0][0]["user_age"] is None
    assert isinstance(chunks[0][1]["user_age"], int)


def test_prepare_batch_payload_missing_columns_raises():
    bad_df = pd.DataFrame([{"sale_price": 10.0}])
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_batch_payload(bad_df)


def test_prepare_batch_payload_empty_dataframe_raises():
    empty_df = pd.DataFrame(columns=REQUIRED_FEATURE_COLUMNS)
    with pytest.raises(ValueError, match="no rows"):
        prepare_batch_payload(empty_df)
