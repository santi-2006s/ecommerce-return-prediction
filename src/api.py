from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/return_model.joblib")
model_store = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        model_store["model"] = joblib.load(MODEL_PATH)
    yield
    model_store.clear()


app = FastAPI(
    title="E-Commerce Return Prediction API",
    description="Predict the probability of an order item being returned at checkout.",
    version="1.0.0",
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


class PredictionResponse(BaseModel):
    return_probability: float
    is_high_risk: bool


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": "model" in model_store}


@app.post("/predict", response_model=PredictionResponse)
def predict_return(payload: OrderPredictionRequest):
    if "model" not in model_store:
        raise HTTPException(status_code=503, detail="Model artifact not loaded")

    input_df = pd.DataFrame([payload.model_dump()])
    prob = float(model_store["model"].predict_proba(input_df)[0, 1])
    return PredictionResponse(
        return_probability=round(prob, 4),
        is_high_risk=prob >= 0.5,
    )