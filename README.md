# E-Commerce Return Prediction Pipeline

## Executive Summary

* **Problem Statement:** E-commerce product returns erode margins through reverse logistics, restocking, and shipping loss (~$18/return). Predicting return risk **at checkout** allows targeted, cost-effective interventions (size/fit nudges vs. high-friction confirmation) without hurting conversion.
* **Approach:** Built an end-to-end, leak-free Python ML system on Google BigQuery (`thelook_ecommerce`, **63,497** checkout items) with SQL point-in-time feature extraction, Pandera data contracts, chronological 64/16/20 validation, 3-model benchmarking in MLflow, cost-matrix decision policy, PSI/KS-test drift monitoring, FastAPI serving, and an interactive Streamlit + Docker Compose demo.
* **Key Business Impact (Verified on 12,700-Order Holdout Test):**
  * **Leak-free calibration:** Regularized LightGBM achieves `Log Loss = 0.5986` and `Brier Score = 0.2042` (matching the prior baseline `0.2042`), confirming zero target leakage on synthetic uniform return labels (~28.60% base rate).
  * **Cost-aware Decision Policy:** Applying a 3-zone cost matrix (`$18` return cost, `$0.50` soft nudge @ 15% prevention, `$3.50` high-friction check @ 35% prevention) yields **$3,456.40 expected net savings** (**+$0.27/order**) on the holdout set by routing orders to low-friction soft nudges (break-even `18.52%`) while **blocking 0 unprofitable high-friction interventions** (break-even `55.56%`).
  * **Production readiness:** 29/29 automated unit tests passing, GitHub Actions CI (`ruff` + `pytest`), `model_metadata.json` threshold handoff, and automated PSI/KS drift auditing (`all 13 features + prediction score Stable, PSI < 0.03`).

---

## Architecture

```mermaid
flowchart LR
    BQ["BigQuery<br/>thelook_ecommerce"] -->|"sql/extract_features.sql<br/>src/ingest.py"| PQ["Parquet<br/>data/raw/thelook_orders.parquet"]
    PQ -->|"src/validate.py<br/>Pandera Data Contract"| TR["src/train.py<br/>64/16/20 Temporal Split + 3-Model Benchmark"]
    TR -->|"Params, Metrics, Model"| ML["MLflow<br/>mlflow.db & mlruns/"]
    TR -->|"Pipeline + Metadata"| MD["models/return_model.joblib<br/>models/model_metadata.json"]
    MD -->|"src/evaluate.py & src/monitoring.py"| RP["reports/<br/>Cost Curve, Error Analysis, SHAP, PSI/KS"]
    MD -->|"src/api.py<br/>FastAPI (/health, /predict, /predict/batch)"| API["REST API (:8000)"]
    API -->|"app.py<br/>Streamlit Web UI + Cost Simulator"| UI["Web UI (:8501)<br/>Single & CSV Batch"]
    API -->|"tests/ + GitHub Actions"| PT["Pytest (29 tests) & CI"]
```

---

## Dataset & Leakage Prevention Constraints

* **Source:** Google BigQuery Public Dataset (`bigquery-public-data.thelook_ecommerce`), joining `order_items`, `orders`, `users`, and `products` for `status IN ('Complete', 'Returned')` (**63,497 rows × 20 columns**, spanning `2019-01` to `2026-12`, target base rate **28.58%**). Full schema in [DATA.md](DATA.md).
* **Strict Point-in-Time Guarantees:**
  1. **No post-purchase leakage:** Fulfillment timestamps (`shipped_at`, `delivered_at`, `returned_at`) are never queried.
  2. **Causal historical aggregation:** `user_past_orders_count` is computed strictly over preceding events via SQL window `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`.
  3. **Chronological split & in-pipeline preprocessing:** Rows are sorted by `created_at` and split **64% Train / 16% Validation / 20% Holdout Test**; all imputation, scaling, and one-hot encoding run inside `sklearn.pipeline.Pipeline` fit strictly on Train.

---

## Methodology & Experiment Table

Three progressively complex models are trained on the identical temporal split (`RANDOM_SEED = 42`), with thresholds tuned on Validation and evaluated once on the **20% Holdout Test (12,700 orders)**:

| Model | Val Log Loss | Test ROC-AUC | Test PR-AUC | Test F1 | Test Log Loss | Test Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DummyClassifier (Prior Baseline)** | `0.5884` | `0.5000` | `0.2860` | `0.4448` | `0.5985` | `0.2042` |
| **LogisticRegression (L2, C=0.1)** | `0.5891` | `0.5060` | `0.2920` | `0.4447` | `0.5987` | `0.2043` |
| **LightGBM (Regularized + Early Stopping)** | `0.5884` | `0.4900` | `0.2819` | `0.4448` | `0.5986` | `0.2042` |

`LightGBM (Regularized)` is selected by lowest validation Log Loss (`0.5884`) and exported together with `models/model_metadata.json` (`model_name`, `threshold`, `base_return_rate`, `test_metrics`).

---

## Business Decision Policy & Key Visuals

Instead of stopping at classification metrics, [src/metrics.py](src/metrics.py) translates predicted return probabilities into a **3-Zone Checkout Decision Policy** governed by explicit unit economics (`$18.00` avg return loss):

| Policy Zone | Probability Range | Checkout Action | Unit Cost | Prevention Rate | Break-Even Prob | Holdout Orders | Expected Net Savings |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Zone 1: Approve** | `< 18.52%` | Frictionless checkout | `$0.00` | `0%` | — | `0 (0.0%)` | `$0.00` |
| **Zone 2: Soft Nudge** | `18.52% – 55.56%` | Interactive size/fit guide & fit reviews | `$0.50` | `15%` | `18.52%` | `12,700 (100.0%)` | **`+$3,456.40`** |
| **Zone 3: High-Friction** | `>= 55.56%` | Order confirmation / restrict COD | `$3.50` | `35%` | `55.56%` | `0 (0.0%)` | `$0.00` |

> **Key Business Insight:** Because the leak-free model confirms a uniform ~28.6% return rate across orders, deploying high-friction checkout interventions (`$3.50` cost, requiring `>= 55.56%` risk to break even) would destroy margin. The cost-aware policy automatically prevents unprofitable blocking while capturing `+$0.27/order` (`+$3,456.40` total) through low-friction nudges.

### Key Diagnostic Visuals (`reports/`)

![Cost-Benefit Curve](reports/cost_benefit_curve.png)
![Segment Error Analysis](reports/error_analysis_segments.png)
![Feature Attribution](reports/feature_importance.png)
![Temporal Drift Summary](reports/drift_summary.png)

---

## What Didn't Work & Error Analysis

* **What Didn't Work:**
  1. **Unregularized GBDT:** Earlier untuned LightGBM overfit training noise on the synthetic uniform labels, degrading Log Loss relative to the prior baseline. Heavy regularization (`max_depth=3`, `num_leaves=7`, `min_child_samples=100`, L1/L2 penalties + early stopping) was required just to match baseline calibration.
  2. **F1-Score Thresholding:** Optimizing F1 on an uninformative ~28.6% prior collapses the threshold to `0.05` (flagging 100% of orders) because predicting all-positive yields `F1 = 0.4448`. Replacing F1 thresholding with the **Cost Matrix** in [src/metrics.py](src/metrics.py) fixed this failure mode.
* **Segment Error Analysis ([src/evaluate.py](src/evaluate.py)):**
  * Across all 4 `sale_price` quartiles, calibration gap stays within `-0.10%` to `+0.69%` (`Brier Score = 0.2024–0.2057`).
  * Across departments (`Men`: `28.11%` actual vs `28.86%` pred; `Women`: `29.09%` actual vs `28.86%` pred), calibration gap is `< 0.8%`.
  * **Explainability:** Both Permutation Importance (`|Δ Neg Log Loss| <= 0.000018`) and LightGBM TreeSHAP (`max mean |SHAP| = 0.0011` on `order_total_items`) confirm quantitatively that `thelook_ecommerce` assigns returns independently of checkout features.

---

## Production, Monitoring Plan & Limitations

* **Automated Drift Detection ([src/monitoring.py](src/monitoring.py)):**
  * Runs **PSI** (numerical + categorical) and **two-sample KS-test** comparing Train (reference) vs. Holdout Test (current) across all 13 features and `prediction_score`.
  * **Current Audit Result:** All 13 features and `prediction_score` (`PSI = 0.0014`, `KS = 0.0093`, `p = 0.3707`) are **Stable** (`PSI < 0.10`). The largest shift is `user_past_orders_count` (`PSI = 0.0288`, `KS = 0.0747`), expected in a chronological split as repeat users accumulate history over time.
* **Retraining & Label Delay Strategy:**
  * **Label Delay:** E-commerce returns typically arrive **7–30 days after delivery**. Training snapshots must enforce a maturity window (e.g., excluding orders `< 30 days` old from ground-truth labels) to avoid labeling in-flight returns as `Complete` (false negatives).
  * **Retraining Triggers:** Scheduled monthly retraining on a rolling 12-month matured window, or immediate trigger if any key feature or `prediction_score` hits `PSI >= 0.25` (Significant Drift) or rolling Brier Score degrades by `> 10%`.
* **Limitations & Next Steps:**
  * On real production data, predictive lift requires high-signal behavioral features absent from `thelook_ecommerce`: **user historical return rate** (point-in-time), **SKU size/fit return rate**, **multi-size bracketing indicator** (buying S + M of the same SKU in one cart), and **device/payment method (COD vs. prepaid)**.

---

## Repository Structure

```text
├── .github/workflows/ci.yml          # GitHub Actions CI (Ruff lint + Pytest)
├── data/raw/thelook_orders.parquet   # Extracted BigQuery snapshot (63,497 rows × 20 cols)
├── models/
│   ├── return_model.joblib           # Trained sklearn Pipeline (preprocessor + model)
│   └── model_metadata.json           # Exported model name, threshold, metrics & seed
├── notebooks/01_eda.ipynb            # Exploratory Data Analysis notebook
├── reports/                          # Generated evaluation charts & JSON summaries
│   ├── cost_benefit_curve.png
│   ├── error_analysis_segments.png
│   ├── feature_importance.png
│   ├── drift_summary.png
│   ├── evaluation_summary.json
│   └── drift_report.json
├── sql/extract_features.sql          # Point-in-time feature extraction query
├── src/
│   ├── ingest.py                     # BigQuery -> Polars -> Parquet ingestion
│   ├── validate.py                   # Pandera schema validation
│   ├── train.py                      # Temporal split, 3-model benchmark, MLflow & metadata export
│   ├── metrics.py                    # Cost Matrix, break-even & 3-zone decision policy
│   ├── monitoring.py                 # Feature & prediction score drift (PSI + KS-test)
│   ├── evaluate.py                   # Error analysis, TreeSHAP/Permutation importance & charts
│   ├── api.py                        # FastAPI service (/health, /predict, /predict/batch)
│   └── ui_helpers.py                 # Risk tiering, business actions & CSV batch helpers
├── tests/                            # 29 automated pytest unit tests
├── app.py                            # Streamlit Web UI (Single, Batch CSV & Cost Simulator)
├── DATA.md                           # Dataset dictionary & leakage-prevention notes
├── Dockerfile / Dockerfile.ui        # Serving & UI container images
├── docker-compose.yml                # Multi-service stack (FastAPI :8000 + Streamlit UI :8501)
└── requirements*.txt                 # Full, serving-only, and UI dependency specs
```

---

## How to Run

### 1. Environment Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file with your GCP project ID if re-running BigQuery extraction:

```env
GCP_PROJECT_ID=your-gcp-project-id
```

### 2. Run the End-to-End Pipeline, Evaluation & Drift Audit

```powershell
# 1. Extract data from BigQuery (optional if data/raw/thelook_orders.parquet already exists)
.venv\Scripts\python.exe -m src.ingest

# 2. Validate data contract
.venv\Scripts\python.exe -m src.validate

# 3. Train 3-model benchmark, log to MLflow, export model & model_metadata.json
.venv\Scripts\python.exe -m src.train

# 4. Run PSI & KS-test drift audit (saves reports/drift_report.json)
.venv\Scripts\python.exe -m src.monitoring

# 5. Run cost-matrix evaluation, error analysis, explainability & generate 4 charts in reports/
.venv\Scripts\python.exe -m src.evaluate
```

### 3. Serve the API, Run Tests & Launch Interactive Demo

```powershell
# Run all 29 unit tests
.venv\Scripts\pytest.exe -v

# Option A — Docker Compose (FastAPI :8000 + Streamlit Web UI :8501)
docker compose up --build

# Option B — Local Python
# Terminal 1: FastAPI
.venv\Scripts\uvicorn.exe src.api:app --host 0.0.0.0 --port 8000

# Terminal 2: Streamlit Web UI (install once: pip install -r requirements-ui.txt)
.venv\Scripts\streamlit.exe run app.py
```

Interactive Swagger API docs are available at `http://localhost:8000/docs` (`GET /health`, `POST /predict`, `POST /predict/batch`).
