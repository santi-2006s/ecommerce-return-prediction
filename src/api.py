import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("return_prediction_api")

MODEL_PATH = Path("models/return_model.joblib")
METADATA_PATH = Path("models/model_metadata.json")
DEFAULT_THRESHOLD = 0.5
model_store: dict[str, object] = {}


def _resolve_threshold(metadata: dict[str, object]) -> float:
    env_value = os.getenv("PREDICTION_THRESHOLD")
    if env_value is not None:
        try:
            parsed = float(env_value)
            if 0.0 <= parsed <= 1.0:
                return parsed
            logger.warning("PREDICTION_THRESHOLD=%s out of [0, 1]; ignoring", env_value)
        except ValueError:
            logger.warning("Invalid PREDICTION_THRESHOLD=%s; ignoring", env_value)

    meta_threshold = metadata.get("threshold")
    if isinstance(meta_threshold, (int, float)) and 0.0 <= float(meta_threshold) <= 1.0:
        return float(meta_threshold)

    return DEFAULT_THRESHOLD


def _load_metadata() -> dict[str, object]:
    if not METADATA_PATH.exists():
        return {}
    try:
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load metadata from %s: %s", METADATA_PATH, exc)
        return {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    metadata = _load_metadata()
    model_store["threshold"] = _resolve_threshold(metadata)
    model_store["model_name"] = str(metadata.get("model_name", "return_model"))

    if MODEL_PATH.exists():
        model_store["model"] = joblib.load(MODEL_PATH)
        logger.info(
            "Loaded model=%s from %s (threshold=%.4f)",
            model_store["model_name"],
            MODEL_PATH,
            model_store["threshold"],
        )
    else:
        logger.warning("Model artifact not found at %s", MODEL_PATH)

    yield
    model_store.clear()


app = FastAPI(
    title="E-Commerce Return Prediction API",
    description="Predict the probability of an order item being returned at checkout.",
    version="1.1.0",
    lifespan=lifespan,
)


class OrderPredictionRequest(BaseModel):
    sale_price: float = Field(..., ge=0, json_schema_extra={"example": 49.99})
    order_total_items: int = Field(..., ge=1, json_schema_extra={"example": 2})
    user_age: int | None = Field(default=None, ge=10, le=110, json_schema_extra={"example": 29})
    product_retail_price: float = Field(..., ge=0, json_schema_extra={"example": 60.0})
    discount_rate: float = Field(..., ge=-0.1, le=1.0, json_schema_extra={"example": 0.1668})
    order_hour: int = Field(..., ge=0, le=23, json_schema_extra={"example": 14})
    order_dayofweek: int = Field(..., ge=1, le=7, json_schema_extra={"example": 3})
    user_past_orders_count: int = Field(..., ge=0, json_schema_extra={"example": 4})
    user_gender: str = Field(..., json_schema_extra={"example": "F"})
    user_country: str = Field(..., json_schema_extra={"example": "United States"})
    user_traffic_source: str = Field(..., json_schema_extra={"example": "Search"})
    product_category: str = Field(..., json_schema_extra={"example": "Jeans"})
    product_department: str = Field(..., json_schema_extra={"example": "Women"})


class BatchPredictionRequest(BaseModel):
    orders: list[OrderPredictionRequest] = Field(..., min_length=1, max_length=500)


class PredictionResponse(BaseModel):
    return_probability: float
    is_high_risk: bool


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int
    high_risk_count: int


def _get_loaded_model():
    if "model" not in model_store:
        raise HTTPException(status_code=503, detail="Model artifact not loaded")
    return model_store["model"]


def _get_threshold() -> float:
    return float(model_store.get("threshold", DEFAULT_THRESHOLD))


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": "model" in model_store,
        "model_name": model_store.get("model_name", "return_model"),
        "threshold": _get_threshold(),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_return(payload: OrderPredictionRequest):
    start = time.perf_counter()
    model = _get_loaded_model()
    threshold = _get_threshold()

    input_df = pd.DataFrame([payload.model_dump()])
    prob = float(model.predict_proba(input_df)[0, 1])
    is_high_risk = prob >= threshold
    latency_ms = (time.perf_counter() - start) * 1000

    logger.info(
        "event=predict latency_ms=%.2f return_probability=%.4f is_high_risk=%s threshold=%.4f",
        latency_ms,
        prob,
        is_high_risk,
        threshold,
    )
    return PredictionResponse(
        return_probability=round(prob, 4),
        is_high_risk=is_high_risk,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_return_batch(payload: BatchPredictionRequest):
    start = time.perf_counter()
    model = _get_loaded_model()
    threshold = _get_threshold()

    input_df = pd.DataFrame([order.model_dump() for order in payload.orders])
    probs = model.predict_proba(input_df)[:, 1]
    predictions = [
        PredictionResponse(
            return_probability=round(float(prob), 4),
            is_high_risk=float(prob) >= threshold,
        )
        for prob in probs
    ]
    high_risk_count = sum(1 for item in predictions if item.is_high_risk)
    latency_ms = (time.perf_counter() - start) * 1000

    logger.info(
        "event=predict_batch count=%d high_risk_count=%d latency_ms=%.2f threshold=%.4f",
        len(predictions),
        high_risk_count,
        latency_ms,
        threshold,
    )
    return BatchPredictionResponse(
        predictions=predictions,
        count=len(predictions),
        high_risk_count=high_risk_count,
    )
