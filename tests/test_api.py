import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import api
from src.train import CAT_FEATURES, NUM_FEATURES, build_preprocessor

SAMPLE_ORDER = {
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
}


def _train_dummy_pipeline() -> Pipeline:
    rows = [
        SAMPLE_ORDER,
        {
            **SAMPLE_ORDER,
            "sale_price": 15.0,
            "order_total_items": 1,
            "user_age": 42,
            "user_gender": "M",
            "product_category": "Tops & Tees",
            "product_department": "Men",
        },
        {
            **SAMPLE_ORDER,
            "sale_price": 120.0,
            "order_total_items": 4,
            "user_age": 23,
            "user_past_orders_count": 10,
        },
        {
            **SAMPLE_ORDER,
            "sale_price": 80.0,
            "order_total_items": 3,
            "user_age": 35,
            "user_country": "Brazil",
        },
    ]
    X = pd.DataFrame(rows)[NUM_FEATURES + CAT_FEATURES]
    y = [0, 0, 1, 1]
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(random_state=42)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    model_file = tmp_path / "return_model.joblib"
    metadata_file = tmp_path / "model_metadata.json"
    joblib.dump(_train_dummy_pipeline(), model_file)
    metadata_file.write_text(
        json.dumps({"model_name": "test_logreg", "threshold": 0.42}),
        encoding="utf-8",
    )

    monkeypatch.setattr(api, "MODEL_PATH", model_file)
    monkeypatch.setattr(api, "METADATA_PATH", metadata_file)
    monkeypatch.delenv("PREDICTION_THRESHOLD", raising=False)

    with TestClient(api.app) as client:
        yield client


def test_health_endpoint(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_name"] == "test_logreg"
    assert data["threshold"] == 0.42


def test_health_respects_env_threshold(tmp_path, monkeypatch):
    model_file = tmp_path / "return_model.joblib"
    joblib.dump(_train_dummy_pipeline(), model_file)

    monkeypatch.setattr(api, "MODEL_PATH", model_file)
    monkeypatch.setattr(api, "METADATA_PATH", tmp_path / "missing_metadata.json")
    monkeypatch.setenv("PREDICTION_THRESHOLD", "0.35")

    with TestClient(api.app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["threshold"] == 0.35


def test_missing_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "does_not_exist.joblib")
    monkeypatch.setattr(api, "METADATA_PATH", tmp_path / "missing_metadata.json")
    monkeypatch.delenv("PREDICTION_THRESHOLD", raising=False)

    with TestClient(api.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
        assert health.json()["threshold"] == 0.5

        single = client.post("/predict", json=SAMPLE_ORDER)
        assert single.status_code == 503

        batch = client.post("/predict/batch", json={"orders": [SAMPLE_ORDER]})
        assert batch.status_code == 503


def test_predict_endpoint_valid_input(api_client):
    response = api_client.post("/predict", json=SAMPLE_ORDER)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["return_probability"] <= 1.0
    assert isinstance(body["is_high_risk"], bool)


def test_predict_endpoint_nullable_age_and_unseen_category(api_client):
    edge_order = {
        **SAMPLE_ORDER,
        "user_age": None,
        "user_country": "Unseen Country",
        "product_category": "Unseen Category",
    }
    response = api_client.post("/predict", json=edge_order)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["return_probability"] <= 1.0


def test_predict_endpoint_invalid_price(api_client):
    invalid_order = {**SAMPLE_ORDER, "sale_price": -10.0}
    response = api_client.post("/predict", json=invalid_order)
    assert response.status_code == 422


def test_predict_batch_endpoint_valid_input(api_client):
    payload = {
        "orders": [
            SAMPLE_ORDER,
            {**SAMPLE_ORDER, "sale_price": 120.0, "order_total_items": 4},
        ]
    }
    response = api_client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert 0 <= body["high_risk_count"] <= 2


def test_predict_batch_endpoint_empty_list_returns_422(api_client):
    response = api_client.post("/predict/batch", json={"orders": []})
    assert response.status_code == 422
