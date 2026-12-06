from fastapi.testclient import TestClient
from src.api import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


def test_predict_endpoint_valid_input():
    sample_order = {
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
    with TestClient(app) as client:
        response = client.post("/predict", json=sample_order)
        assert response.status_code == 200
        body = response.json()
        assert 0.0 <= body["return_probability"] <= 1.0
        assert isinstance(body["is_high_risk"], bool)


def test_predict_endpoint_invalid_price():
    invalid_order = {
        "sale_price": -10.0,  # ราคาติดลบ ต้องไม่ผ่านการตรวจสอบ
        "order_total_items": 1,
        "user_age": 25,
        "product_retail_price": 50.0,
        "discount_rate": 0.0,
        "order_hour": 10,
        "order_dayofweek": 2,
        "user_past_orders_count": 0,
        "user_gender": "M",
        "user_country": "United States",
        "user_traffic_source": "Organic",
        "product_category": "Tops & Tees",
        "product_department": "Men",
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=invalid_order)
        assert response.status_code == 422