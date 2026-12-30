from datetime import datetime, timezone
import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.validate import validate_data

DATA_PATH = Path("data/raw/thelook_orders.parquet")
MODEL_OUTPUT_PATH = Path("models/return_model.joblib")
METADATA_OUTPUT_PATH = Path("models/model_metadata.json")
RANDOM_SEED = 42

NUM_FEATURES = [
    "sale_price",
    "order_total_items",
    "user_age",
    "product_retail_price",
    "discount_rate",
    "order_hour",
    "order_dayofweek",
    "user_past_orders_count",
]

CAT_FEATURES = [
    "user_gender",
    "user_country",
    "user_traffic_source",
    "product_category",
    "product_department",
]


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUM_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CAT_FEATURES,
            ),
        ]
    )


def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.05, 0.95, 91):
        score = f1_score(y_true, (y_prob >= thresh).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 2)


def evaluate_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "threshold": threshold,
    }


def train_pipeline() -> dict[str, dict[str, float]]:
    df = pl.read_parquet(DATA_PATH)
    df = validate_data(df).sort("created_at")

    # Chronological split: 64% Train / 16% Validation / 20% Holdout Test
    test_split_idx = int(df.height * 0.8)
    val_split_idx = int(test_split_idx * 0.8)

    train_df = df.slice(0, val_split_idx)
    val_df = df.slice(val_split_idx, test_split_idx - val_split_idx)
    test_df = df.slice(test_split_idx, df.height - test_split_idx)

    feature_cols = NUM_FEATURES + CAT_FEATURES
    X_train = train_df.select(feature_cols).to_pandas()
    y_train = train_df["is_returned"].to_numpy()
    X_val = val_df.select(feature_cols).to_pandas()
    y_val = val_df["is_returned"].to_numpy()
    X_test = test_df.select(feature_cols).to_pandas()
    y_test = test_df["is_returned"].to_numpy()

    # 1. DummyClassifier (Prior Baseline)
    dummy_clf = Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", DummyClassifier(strategy="prior")),
        ]
    )
    dummy_clf.fit(X_train, y_train)

    # 2. LogisticRegression (Linear Baseline with L2 Regularization)
    logreg_params = {"C": 0.1, "max_iter": 1000, "random_state": RANDOM_SEED}
    logreg_clf = Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(**logreg_params)),
        ]
    )
    logreg_clf.fit(X_train, y_train)

    # 3. LightGBM (Regularized + Early Stopping on Validation Set)
    lgbm_params = {
        "n_estimators": 500,
        "learning_rate": 0.03,
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    lgbm_preprocessor = build_preprocessor(scale_numeric=False)
    X_train_t = lgbm_preprocessor.fit_transform(X_train)
    X_val_t = lgbm_preprocessor.transform(X_val)

    lgbm_model = LGBMClassifier(**lgbm_params)
    lgbm_model.fit(
        X_train_t,
        y_train,
        eval_set=[(X_val_t, y_val)],
        callbacks=[early_stopping(stopping_rounds=30, verbose=False)],
    )
    lgbm_clf = Pipeline(
        [
            ("preprocessor", lgbm_preprocessor),
            ("model", lgbm_model),
        ]
    )

    candidates = [
        ("dummy_prior", dummy_clf, {"strategy": "prior"}),
        ("logistic_regression", logreg_clf, logreg_params),
        (
            "lightgbm_regularized",
            lgbm_clf,
            {**lgbm_params, "best_iteration": int(lgbm_model.best_iteration_ or lgbm_params["n_estimators"])},
        ),
    ]

    mlflow.set_experiment("ecommerce-return-prediction")
    results: dict[str, dict[str, float]] = {}
    best_model_name = ""
    best_model_pipeline = None
    best_val_log_loss = float("inf")

    for name, pipeline, params in candidates:
        val_prob = pipeline.predict_proba(X_val)[:, 1]
        best_thresh = tune_threshold(y_val, val_prob)
        val_loss = float(log_loss(y_val, val_prob))

        test_prob = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, test_prob, best_thresh)
        metrics["val_log_loss"] = round(val_loss, 4)
        results[name] = metrics

        with mlflow.start_run(run_name=name):
            mlflow.log_params(params)
            mlflow.log_param("model_name", name)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("val_rows", len(X_val))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_metrics(metrics)

            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                skops_trusted_types=[
                    "collections.OrderedDict",
                    "lightgbm.basic.Booster",
                    "lightgbm.sklearn.LGBMClassifier",
                    "numpy.dtype",
                ],
            )

        if name != "dummy_prior" and val_loss < best_val_log_loss:
            best_val_log_loss = val_loss
            best_model_name = name
            best_model_pipeline = pipeline

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model_pipeline, MODEL_OUTPUT_PATH)

    best_metrics = results[best_model_name]
    metadata = {
        "model_name": best_model_name,
        "threshold": best_metrics["threshold"],
        "base_return_rate": round(float(y_train.mean()), 4),
        "val_log_loss": best_metrics["val_log_loss"],
        "test_metrics": best_metrics,
        "random_seed": RANDOM_SEED,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    METADATA_OUTPUT_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Selected & exported model: {best_model_name} -> {MODEL_OUTPUT_PATH}")
    print(f"Exported model metadata -> {METADATA_OUTPUT_PATH}")
    for name, metrics in results.items():
        print(f"  [{name}] {metrics}")

    return results


if __name__ == "__main__":
    train_pipeline()