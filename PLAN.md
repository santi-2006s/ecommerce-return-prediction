# Project Plan — ecommerce-return-prediction2

## 1. เป้าหมายโปรเจกต์ (Project Goal & Target Role)
- **Objective:** สร้าง end-to-end, modular Python ML pipeline (หลีกเลี่ยง monolithic notebook) สำหรับทำนายความน่าจะเป็นที่สินค้าอีคอมเมิร์ซจะถูกคืน (`is_returned` = 1 vs 0) ณ ตอน checkout
- **Purpose:** โปรเจกต์ Portfolio สำหรับสาย Data Science / ML Engineer แสดงแนวปฏิบัติระดับ production ได้แก่ Data Contracts, Experiment Tracking, Temporal Validation, Containerized REST API (Docker), และ Automated Testing

## 2. ข้อมูลและข้อจำกัดสำคัญ (Dataset & Constraints)
- **Source:** Google BigQuery (`bigquery-public-data.thelook_ecommerce`) join 4 ตาราง (`order_items`, `orders`, `users`, `products`) เฉพาะ `status IN ('Complete', 'Returned')` -> **63,497 rows × 20 cols** (`data/raw/thelook_orders.parquet`)
- **Strict Leakage Prevention:** ใช้เฉพาะ point-in-time features ณ ตอน checkout (รวม `user_past_orders_count` ที่คำนวณผ่าน SQL window `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`) และห้ามใช้ post-purchase timestamps (`shipped_at`, `delivered_at`)
- **Synthetic Data Baseline:** เนื่องจาก `thelook_ecommerce` สุ่ม label การคืนสินค้าแบบ uniform (~28.58% base rate) โมเดลที่ไม่มี leakage จึงได้ `ROC-AUC ~0.4876`, `PR-AUC ~0.2775`, `F1 ~0.3362`
- **Tech Stack & Env:** Windows (PowerShell), Python 3.12 (`.venv`), BigQuery, Polars, Pandera, scikit-learn (`Pipeline` + `ColumnTransformer`), LightGBM, MLflow (ต้องใส่ `skops_trusted_types`), FastAPI, Uvicorn, Pydantic, Pytest, Docker (CLI v29.2.0)

## 3. สถานะปัจจุบัน — ตรวจสอบจริงแล้ว (Verified Progress)
### เสร็จแล้ว (Done)
- [x] **GCP & Environment Setup:** `.venv`, `requirements.txt`, `.env` (`GCP_PROJECT_ID`), `.gitignore` (กัน `.env`, `.venv/`, `data/`, `models/`, `mlruns/`, `mlflow.db`)
- [x] **Data Ingestion (`sql/extract_features.sql`, `src/ingest.py`):** ดึงข้อมูลจาก BigQuery ลง `data/raw/thelook_orders.parquet` เรียบร้อย
- [x] **Data Validation (`src/validate.py`):** Pandera Polars `DataFrameSchema` ผ่านการตรวจสอบแล้ว
- [x] **EDA & Data Dictionary (`notebooks/01_eda.ipynb`, `DATA.md`):** เสร็จสมบูรณ์และ commit แล้ว (`a3d0775`)
- [x] **Model Training (`src/train.py`):** 80/20 temporal split (`created_at`), `Pipeline` (`ColumnTransformer` + `LGBMClassifier`), log ลง MLflow และ export `models/return_model.joblib` เรียบร้อย
- [x] **FastAPI Service (`src/api.py`):** เขียนเสร็จแล้ว (`/health`, `/predict` + Pydantic validation)
- [x] **Automated API Tests (`tests/test_api.py`):** เขียนเสร็จและรัน `.venv\Scripts\pytest.exe -v` ผ่านครบ **3/3 tests**
- [x] **Docker Ignore (`.dockerignore`):** สร้างแล้ว (exclude `.venv`, `.git`, `.env`, `data/`, `mlruns/`, `mlflow.db`, `notebooks/`, `tests/` โดยเก็บ `models/` ไว้ให้ container โหลด)
- [x] **Documentation Draft (`README.md`):** เขียนเนื้อหาครบแล้ว แต่ติด git merge conflict ค้างอยู่

## 4. งานที่ยังเหลือ / ขั้นถัดไป (Remaining Tasks — เรียงตามลำดับ)
1. [x] **สร้าง `Dockerfile` และทดสอบ Docker Container**
   - สร้าง `Dockerfile` (Python 3.12-slim + `libgomp1` + `requirements.txt` + `src/` + `models/return_model.joblib` + non-root `appuser` + `uvicorn src.api:app --host 0.0.0.0 --port 8000`)
   - Build image (`docker build -t return-prediction-api .`) สำเร็จ
   - รัน container และ verify endpoints (`GET /health` -> `{"status":"ok","model_loaded":true}`, `POST /predict` -> `200`, `GET /docs` -> `200`) บนพอร์ต `8000` เรียบร้อย
2. [x] **แก้ Git Merge Conflict ใน `README.md` และเพิ่มส่วน Docker**
   - แก้ conflict (`AA README.md` / `.git/MERGE_HEAD`) โดยเก็บเนื้อหาเต็มของฝั่ง `HEAD`
   - อัปเดต Tech Stack, Repository Structure และเพิ่ม `### 4. Run with Docker` ใน `README.md` เรียบร้อย
3. [x] **Verify ความสะอาดและ Push ขึ้น GitHub (`origin/main`)**
   - รัน `.venv\Scripts\pytest.exe -v` ผ่านครบ 3/3 tests
   - ตรวจสอบ `git status` และ `.gitignore` ว่าไม่หลุด `.env`, `.venv/`, `data/`, `models/`, `mlruns/`, `mlflow.db`
   - Commit การเปลี่ยนแปลง (`Dockerfile`, `README.md`, `AGENTS.md`, `PLAN.md`) และ `git push origin main`

### เฟส 2 — API Serving, Testing, CI & Docs (อนุมัติแล้ว: ทำข้อ 2, 3, 4)
1. [x] **API Serving & Docker Optimization (`src/api.py`, `requirements-serve.txt`, `Dockerfile`)**
   - เพิ่มการอ่าน `PREDICTION_THRESHOLD` env var + optional `models/model_metadata.json`, เพิ่ม `POST /predict/batch` และ structured logging
   - แยก `requirements-serve.txt` และเพิ่ม `HEALTHCHECK` ใน `Dockerfile`
2. [x] **ขยาย Automated Tests (`tests/test_validate.py`, `tests/test_train.py`, `tests/test_api.py`)**
3. [x] **เพิ่ม GitHub Actions CI (`.github/workflows/ci.yml`) และอัปเดต `README.md`**
4. [x] **Verify Tests + Lint และเตรียมคำสั่ง `git commit` / `git push`**

### เฟส 3 — Interactive Streamlit Web UI & Docker Compose (แนวทางที่ 1)
1. [x] **สร้าง Decisioning Logic & Streamlit App (`src/ui_helpers.py`, `app.py`)**
2. [x] **เพิ่ม UI Dependencies & Docker Compose (`requirements-ui.txt`, `Dockerfile.ui`, `docker-compose.yml`)**
3. [x] **เพิ่ม Unit Tests (`tests/test_ui_helpers.py`) และอัปเดต `README.md`**
4. [x] **Verify Tests + Syntax Check และเตรียมคำสั่ง `git commit` / `git push`**

## 5. บันทึกความคืบหน้าล่าสุด (Session Log)
- **2026-12-07:** ตรวจสอบสถานะ repo จริงเทียบกับ handoff context เก่า — ยืนยันว่า `src/api.py`, `tests/test_api.py` (pytest 3/3 passed), `notebooks/01_eda.ipynb`, `DATA.md`, และ `.dockerignore` เสร็จแล้ว เหลือหลัก ๆ คือ `Dockerfile` + ทดสอบรัน container, แก้ merge conflict ใน `README.md`, และ push ขึ้น GitHub (รอผู้ใช้ตรวจและอนุมัติ `PLAN.md`)
- **2026-12-07 (Completed 100%):** สร้าง `Dockerfile` และ build + ทดสอบ container (`/health`, `/predict`, `/docs`) ผ่านทั้งหมด, แก้ merge conflict ใน `README.md` พร้อมเพิ่มคู่มือ Docker, รัน `pytest` ผ่าน 3/3 และเตรียม commit/push ขึ้น `origin/main`
- **2026-12-07 (Model Benchmark & Regularization):** ปรับ `src/train.py` เป็น temporal split 64/16/20 เปรียบเทียบ `DummyClassifier` (`ROC-AUC=0.5000`, `PR-AUC=0.2860`, `F1=0.4448`), `LogisticRegression` (`ROC-AUC=0.5060`, `PR-AUC=0.2920`, `F1=0.4447`), และ `LightGBM Regularized` (`ROC-AUC=0.4900`, `PR-AUC=0.2819`, `F1=0.4448`, `Log Loss=0.5986`), อัปเดต `README.md`, รัน `pytest` ผ่านครบ 3/3 และ commit & push ขึ้น `origin/main` เรียบร้อย
- **2026-12-09 (Phase 2 — Serving, Tests, CI & Docs):** อัปเดต `src/api.py` (รองรับ `PREDICTION_THRESHOLD` env var + `model_metadata.json`, เพิ่ม `POST /predict/batch`, structured logging), แยก `requirements-serve.txt` + เพิ่ม `HEALTHCHECK` ใน `Dockerfile`, ขยาย test suite (`tests/test_api.py`, `tests/test_train.py`, `tests/test_validate.py`) รัน `pytest -v` ผ่านครบ **15/15**, เพิ่ม `.github/workflows/ci.yml` และอัปเดต `README.md` พร้อมเตรียมคำสั่ง commit/push
- **2026-12-09 (Phase 3 — Streamlit Web UI & Docker Compose):** สร้าง `src/ui_helpers.py`, `app.py` (Single Order + Batch CSV Upload/Download + Risk Tier/Business Action), `requirements-ui.txt`, `Dockerfile.ui`, `docker-compose.yml`, `tests/test_ui_helpers.py` และอัปเดต `README.md`, รัน `py_compile` และ `pytest -v` ผ่านครบ **20/20**
