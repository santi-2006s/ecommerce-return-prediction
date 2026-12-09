import numpy as np
import pandas as pd

from src.train import (
    CAT_FEATURES,
    NUM_FEATURES,
    build_preprocessor,
    evaluate_predictions,
    tune_threshold,
)


def _sample_feature_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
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
                "sale_price": 19.99,
                "order_total_items": 1,
                "user_age": np.nan,
                "product_retail_price": 25.0,
                "discount_rate": 0.2,
                "order_hour": 9,
                "order_dayofweek": 1,
                "user_past_orders_count": 0,
                "user_gender": "M",
                "user_country": "Brazil",
                "user_traffic_source": "Organic",
                "product_category": "Tops & Tees",
                "product_department": "Men",
            },
        ]
    )


def test_build_preprocessor_handles_missing_and_unseen_categories():
    train_df = _sample_feature_df()[NUM_FEATURES + CAT_FEATURES]
    unseen_df = train_df.iloc[[0]].copy()
    unseen_df.loc[:, "user_age"] = np.nan
    unseen_df.loc[:, "product_category"] = "Unseen Category"
    unseen_df.loc[:, "user_country"] = "Mars"

    for scale_numeric in (False, True):
        preprocessor = build_preprocessor(scale_numeric=scale_numeric)
        X_train = preprocessor.fit_transform(train_df)
        X_unseen = preprocessor.transform(unseen_df)

        assert X_train.shape[0] == 2
        assert X_unseen.shape == (1, X_train.shape[1])
        assert not np.isnan(X_train).any()
        assert not np.isnan(X_unseen).any()


def test_tune_threshold_finds_separating_threshold():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.25, 0.75, 0.8, 0.9])

    threshold = tune_threshold(y_true, y_prob)
    assert 0.25 < threshold <= 0.75


def test_evaluate_predictions_returns_expected_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.3, 0.7, 0.9])

    metrics = evaluate_predictions(y_true, y_prob, threshold=0.5)
    expected_keys = {
        "roc_auc",
        "pr_auc",
        "f1_score",
        "log_loss",
        "brier_score",
        "threshold",
    }
    assert set(metrics.keys()) == expected_keys
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["threshold"] == 0.5
