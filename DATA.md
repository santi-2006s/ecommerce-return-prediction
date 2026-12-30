# Dataset Documentation (`thelook_orders.parquet`)

This document describes the dataset extracted for the **E-Commerce Return Prediction** pipeline, including its source tables, schema, data contract, and point-in-time feature engineering rules.

---

## 1. Source & Extraction Summary

* **Source:** Google BigQuery Public Dataset (`bigquery-public-data.thelook_ecommerce`)
* **Joined Tables:** `order_items` (`oi`), `orders` (`o`), `users` (`u`), `products` (`p`)
* **Filter Condition:** `oi.status IN ('Complete', 'Returned')`
* **Extraction Query:** [sql/extract_features.sql](sql/extract_features.sql)
* **Output Artifact:** `data/raw/thelook_orders.parquet`
* **Snapshot Dimensions:** **63,497 rows × 20 columns**
* **Time Span (`created_at`):** `2019-01-29 23:21:40+00:00` to `2026-12-08 22:45:56.792122+00:00`
* **Target Base Rate (`is_returned = 1`):** **28.58%**

---

## 2. Data Dictionary (20 Columns)

| Column | Polars Type | Nulls | Role | Description & Constraints |
| :--- | :--- | :---: | :--- | :--- |
| `order_item_id` | `Int64` | 0 | Identifier | Unique ID of the order item (`unique=True`, `nullable=False`). |
| `order_id` | `Int64` | 0 | Identifier | Parent order ID. |
| `user_id` | `Int64` | 0 | Identifier | Customer ID. |
| `product_id` | `Int64` | 0 | Identifier | Product SKU ID. |
| `created_at` | `Datetime(us, UTC)` | 0 | Timestamp | Checkout timestamp used for chronological 64/16/20 train-val-test split. |
| `is_returned` | `Int64` | 0 | **Target** | Binary label: `1` if `status == 'Returned'`, `0` if `status == 'Complete'`. |
| `sale_price` | `Float64` | 0 | Numerical Feature | Actual item sale price at checkout (`>= 0.0`). |
| `product_retail_price` | `Float64` | 0 | Numerical Feature | Listed retail price of the product (`>= 0.0`). |
| `discount_rate` | `Float64` | 0 | Numerical Feature | `(product_retail_price - sale_price) / NULLIF(product_retail_price, 0)` rounded to 4 decimals (`[-0.1, 1.0]`). |
| `order_total_items` | `Int64` | 0 | Numerical Feature | Total number of items in the parent order (`>= 1`). |
| `order_hour` | `Int64` | 0 | Numerical Feature | Hour of `created_at` in UTC (`0`–`23`). |
| `order_dayofweek` | `Int64` | 0 | Numerical Feature | Day of week of `created_at` (`1`–`7`, BigQuery `DAYOFWEEK`). |
| `user_age` | `Int64` | 0 | Numerical Feature | Customer age (`10`–`110`). |
| `user_past_orders_count` | `Int64` | 0 | Numerical Feature | Prior order items by the same user strictly before the current checkout (`>= 0`). |
| `user_gender` | `String` | 0 | Categorical Feature | Customer gender (e.g., `F`, `M`). |
| `user_country` | `String` | 0 | Categorical Feature | Customer country. |
| `user_traffic_source` | `String` | 0 | Categorical Feature | Acquisition channel (e.g., `Search`, `Organic`). |
| `product_category` | `String` | 0 | Categorical Feature | Product category (e.g., `Jeans`, `Tops & Tees`). |
| `product_department` | `String` | 0 | Categorical Feature | Product department (`Men`, `Women`). |
| `product_brand` | `String` | 57 | Metadata (Unused) | Product brand name; not included in the 13 model features. |

---

## 3. Point-in-Time & Leakage Prevention

To mirror real-world checkout inference, only information available **at or before `created_at`** is included:

1. **Excluded Post-Purchase Columns:** Fulfillment timestamps such as `shipped_at`, `delivered_at`, and `returned_at` are never queried.
2. **Leak-Free Historical Aggregation:** `user_past_orders_count` is computed in SQL using:
   ```sql
   COUNT(order_item_id) OVER (
       PARTITION BY user_id
       ORDER BY created_at
       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
   )
   ```
   This guarantees future orders never leak into past rows.
3. **Temporal Train-Validation-Test Split:** [src/train.py](src/train.py) sorts rows by `created_at` and uses the first 64% for training, the next 16% for validation/early stopping, and the latest 20% (12,700 rows) for holdout evaluation.

---

## 4. Data Contract (`pandera.polars`)

Before training, [src/validate.py](src/validate.py) enforces `order_schema` (`strict=False`):
* `order_item_id`: non-null, unique `int`
* `sale_price`: non-null `float >= 0.0`
* `is_returned`: non-null `int` in `{0, 1}`
* `order_total_items`: non-null `int >= 1`
* `user_age`: nullable `int` in `[10, 110]`
* `discount_rate`: nullable `float` in `[-0.1, 1.0]`
* `user_past_orders_count`: non-null `int >= 0`

---

## 5. Synthetic Dataset Characteristics

`thelook_ecommerce` is a synthetic dataset in which order item return statuses are assigned with an approximately uniform random probability (~28.58%) across product departments, prices, customer demographics, and time. Consequently, a properly leak-free model achieves near-baseline discrimination on the 20% holdout split (`LightGBM Regularized`: `ROC-AUC = 0.4900`, `PR-AUC = 0.2819`, `Log Loss = 0.5986`, `Brier Score = 0.2042`; `LogisticRegression`: `ROC-AUC = 0.5060`, `PR-AUC = 0.2920`), which is expected and documented in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) and `reports/evaluation_summary.json`.
