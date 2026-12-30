import os
from pathlib import Path

import polars as pl
from dotenv import load_dotenv
from google.cloud import bigquery

load_dotenv()

SQL_PATH = Path("sql/extract_features.sql")
OUTPUT_PATH = Path("data/raw/thelook_orders.parquet")


def run_ingest() -> None:
    project_id = os.getenv("GCP_PROJECT_ID")
    client = bigquery.Client(project=project_id) if project_id else bigquery.Client()

    query = SQL_PATH.read_text(encoding="utf-8")
    print("Running BigQuery extraction...")

    arrow_table = client.query(query).to_arrow()
    df = pl.from_arrow(arrow_table)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(OUTPUT_PATH)
    print(f"Saved {df.height:,} rows and {df.width} columns to {OUTPUT_PATH}")


if __name__ == "__main__":
    run_ingest()