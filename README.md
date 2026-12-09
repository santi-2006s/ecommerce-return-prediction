# E-Commerce Return Prediction Pipeline

An end-to-end, modular Python machine learning pipeline that predicts the probability of an e-commerce order item being returned (`is_returned`) **at checkout**. Built with production ML engineering practices: SQL point-in-time feature extraction, Pandera data contracts, chronological validation, MLflow experiment tracking, FastAPI serving, and automated API testing.

---

## Architecture

```mermaid
flowchart LR
    BQ["BigQuery<br/>thelook_ecommerce"] -->|"sql/extract_features.sql<br/>src/ingest.py"| PQ["Parquet<br/>data/raw/thelook_orders.parquet"]
    PQ -->|"src/validate.py<br/>Pandera Data Contract"| TR["src/train.py<br/>64/16/20 Temporal Split + 3-Model Benchmark"]
    TR -->|"Params, Metrics, Model"| ML["MLflow<br/>mlflow.db & mlruns/"]
    TR -->|"Serialized Pipeline"| MD["models/return_model.joblib"]
    MD -->|"src/api.py<br/>FastAPI (/health, /predict, /predict/batch)"| API["REST API (:8000)"]
    API -->|"app.py<br/>Streamlit Web UI"| UI["Web UI (:8501)<br/>Single & CSV Batch"]
    API -->|"tests/ + GitHub Actions"| PT["Pytest & CI"]
```

---

## Tech Stack

* **Ingestion & Storage:** Google Cloud BigQuery (`google-cloud-bigquery`), `pyarrow`, `polars`, Parquet
* **Data Validation:** `pandera[polars]`
* **ML & Experiment Tracking:** `scikit-learn` (`Pipeline`, `ColumnTransformer`), `lightgbm`, `mlflow`
* **Serving, Testing & CI:** `fastapi`, `uvicorn`, `pydantic`, `pytest`, `httpx`, Docker, GitHub Actions (`ruff` + `pytest`)

---

## Repository Structure

```text
├── .github/workflows/ci.yml          # GitHub Actions CI (Ruff lint + Pytest)
├── data/raw/thelook_orders.parquet   # Extracted BigQuery snapshot (63,497 rows × 20 cols)
├── models/return_model.joblib        # Trained sklearn Pipeline (preprocessor + model)
├── notebooks/01_eda.ipynb            # Exploratory Data Analysis notebook
├── sql/extract_features.sql          # Point-in-time feature extraction query
├── src/
│   ├── ingest.py                     # BigQuery -> Polars -> Parquet ingestion
│   ├── validate.py                   # Pandera schema validation
│   ├── train.py                      # Temporal split, 3-model benchmark, MLflow logging & export
│   ├── api.py                        # FastAPI service (/health, /predict, /predict/batch)
│   └── ui_helpers.py                 # Risk tiering, business actions & CSV batch payload helpers
├── tests/
│   ├── test_api.py                   # FastAPI TestClient unit tests (single, batch, 503, edge cases)
│   ├── test_train.py                 # Preprocessor, threshold tuning & metric evaluation tests
│   ├── test_ui_helpers.py            # Risk tiering & CSV batch preprocessing tests
│   └── test_validate.py              # Pandera data contract tests
├── app.py                            # Streamlit Web UI (Single Order & Batch CSV Upload/Download)
├── DATA.md                           # Detailed dataset dictionary & leakage-prevention notes
├── Dockerfile                        # Lightweight serving image with non-root user & HEALTHCHECK
├── Dockerfile.ui                     # Streamlit Web UI container image
├── docker-compose.yml                # Multi-service stack (FastAPI :8000 + Streamlit UI :8501)
├── requirements.txt                  # Full pipeline & development dependencies
├── requirements-serve.txt            # Minimal runtime dependencies for Docker API serving
├── requirements-ui.txt               # Streamlit UI runtime dependencies
└── .dockerignore                     # Docker build exclusions
```

---

## Quickstart

### 1. Environment Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file with your GCP project ID (and authenticate with `gcloud auth application-default login` if re-running BigQuery ingestion):

```env
GCP_PROJECT_ID=your-gcp-project-id
```

### 2. Run the Pipeline

```powershell
# 1. Extract data from BigQuery (optional if data/raw/thelook_orders.parquet already exists)
.venv\Scripts\python.exe -m src.ingest

# 2. Validate data contract
.venv\Scripts\python.exe -m src.validate

# 3. Train model and log run to MLflow
.venv\Scripts\python.exe -m src.train
```

### 3. Serve the API & Run Tests

```powershell
# Start FastAPI server
.venv\Scripts\uvicorn.exe src.api:app --host 0.0.0.0 --port 8000

# Run unit tests
.venv\Scripts\pytest.exe -v
```

Interactive Swagger docs are available at `http://localhost:8000/docs` when the server is running.

### 4. Run with Docker

Ensure `models/return_model.joblib` exists locally first (run `.venv\Scripts\python.exe -m src.train` if needed, since `models/` is excluded from git), then build and run the lightweight serving image (built from `requirements-serve.txt` with a built-in `HEALTHCHECK`):

```powershell
# Build image
docker build -t return-prediction-api .

# Run container on port 8000 (optional: override decision threshold via env var)
docker run -p 8000:8000 -e PREDICTION_THRESHOLD=0.5 return-prediction-api
```

Once running, verify the service at `http://localhost:8000/health` and interactive docs at `http://localhost:8000/docs`.

### 5. Run the Interactive Web UI (Single Order & CSV Batch)

**Option A — Docker Compose (API + Web UI together):**

```powershell
docker compose up --build
```

Then open the Web UI at `http://localhost:8501` (FastAPI runs on `http://localhost:8000`).

**Option B — Local Python:**

```powershell
# Install UI dependencies once
pip install -r requirements-ui.txt

# In terminal 1: start FastAPI
.venv\Scripts\uvicorn.exe src.api:app --host 0.0.0.0 --port 8000

# In terminal 2: start Streamlit UI
.venv\Scripts\streamlit.exe run app.py
```

---

## API Reference

* `GET /health` — Returns service health, `model_loaded`, `model_name`, and active `threshold` (resolved from `PREDICTION_THRESHOLD` env var → `models/model_metadata.json` → default `0.5`).
* `POST /predict` — Accepts 13 point-in-time checkout features and returns:
  ```json
  {
    "return_probability": 0.2861,
    "is_high_risk": false
  }
  ```
* `POST /predict/batch` — Accepts `{"orders": [...]}` (1–500 items) and returns `predictions`, `count`, and `high_risk_count`.

---

## Model Evaluation & Synthetic Dataset Findings

Models are trained on a **chronological 64% Train / 16% Validation / 20% Test split** (`created_at`), with decision thresholds tuned on the validation set and all runs tracked in MLflow. Evaluating on the **20% holdout test split** yields:

| Model | ROC-AUC | PR-AUC | F1-Score | Log Loss | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DummyClassifier (Prior Baseline)** | `0.5000` | `0.2860` | `0.4448` | `0.5985` | `0.2042` |
| **LogisticRegression (L2, C=0.1)** | `0.5060` | `0.2920` | `0.4447` | `0.5987` | `0.2043` |
| **LightGBM (Regularized + Early Stopping)** | `0.4900` | `0.2819` | `0.4448` | `0.5986` | `0.2042` |

### Why are the metrics near baseline?
* **Strict Leakage Prevention:** Post-purchase fulfillment timestamps (`shipped_at`, `delivered_at`) are excluded, and `user_past_orders_count` is computed strictly over preceding orders (`ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`).
* **Synthetic Data Generation:** In `bigquery-public-data.thelook_ecommerce`, return labels are assigned with an approximately uniform ~28.58% probability across categories, prices, demographics, and time (verified in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) and [DATA.md](DATA.md)). A leak-free model therefore converges to the ~0.286 base rate, as confirmed by the near-identical performance against `DummyClassifier(strategy="prior")`.
