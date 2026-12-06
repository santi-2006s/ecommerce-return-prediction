from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.validate import validate_data

DATA_PATH = Path("data/raw/thelook_orders.parquet")
MODEL_OUTPUT_PATH = Path("models/return_model.joblib")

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


def train_pipeline() -> None:
    df = pl.read_parquet(DATA_PATH)
    df = validate_data(df).sort("created_at")

    # แบ่งข้อมูลตามเวลา (80% แรกเป็น Train, 20% ล่าสุดเป็น Test)
    split_idx = int(df.height * 0.8)
    train_df = df.slice(0, split_idx)
    test_df = df.slice(split_idx, df.height - split_idx)

    feature_cols = NUM_FEATURES + CAT_FEATURES
    X_train = train_df.select(feature_cols).to_pandas()
    y_train = train_df["is_returned"].to_numpy()
    X_test = test_df.select(feature_cols).to_pandas()
    y_test = test_df["is_returned"].to_numpy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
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

    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    clf = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", LGBMClassifier(**params)),
        ]
    )

    mlflow.set_experiment("ecommerce-return-prediction")
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))

        clf.fit(X_train, y_train)

        y_prob = clf.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        metrics = {
            "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
            "pr_auc": round(average_precision_score(y_test, y_prob), 4),
            "f1_score": round(f1_score(y_test, y_pred), 4),
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            clf,
            name="model",
            skops_trusted_types=[
                "collections.OrderedDict",
                "lightgbm.basic.Booster",
                "lightgbm.sklearn.LGBMClassifier",
                "numpy.dtype",
            ],
        )

        MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, MODEL_OUTPUT_PATH)

        print("Training completed. Metrics:", metrics)


if __name__ == "__main__":
    train_pipeline()