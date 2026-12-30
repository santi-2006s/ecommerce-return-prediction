import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import ks_2samp

from src.train import CAT_FEATURES, DATA_PATH, MODEL_OUTPUT_PATH, NUM_FEATURES
from src.validate import validate_data

REPORT_OUTPUT_PATH = Path("reports/drift_report.json")


def classify_psi(psi_value: float) -> str:
    """Classify PSI drift severity using standard industry thresholds."""
    if psi_value < 0.10:
        return "Stable"
    if psi_value < 0.25:
        return "Moderate"
    return "Significant"


def calculate_psi_numeric(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) for a numerical feature."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / len(ref), eps, None)
    cur_pct = np.clip(cur_counts / len(cur), eps, None)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(psi, 6)


def calculate_psi_categorical(
    reference: pd.Series,
    current: pd.Series,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) for a categorical feature."""
    ref_dist = reference.fillna("Unknown").astype(str).value_counts(normalize=True)
    cur_dist = current.fillna("Unknown").astype(str).value_counts(normalize=True)
    categories = sorted(set(ref_dist.index) | set(cur_dist.index))

    if not categories:
        return 0.0

    ref_pct = np.array([max(float(ref_dist.get(cat, 0.0)), eps) for cat in categories])
    cur_pct = np.array([max(float(cur_dist.get(cat, 0.0)), eps) for cat in categories])

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(psi, 6)


def calculate_ks_test(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Run two-sample Kolmogorov-Smirnov test for a numerical feature."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if len(ref) == 0 or len(cur) == 0:
        return 0.0, 1.0

    stat, p_value = ks_2samp(ref, cur)
    return round(float(stat), 6), round(float(p_value), 6)


def run_drift_report(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    num_features: list[str] = NUM_FEATURES,
    cat_features: list[str] = CAT_FEATURES,
    ref_scores: np.ndarray | None = None,
    cur_scores: np.ndarray | None = None,
) -> list[dict[str, object]]:
    """Compute PSI and KS-test drift report across features and optional model scores."""
    rows: list[dict[str, object]] = []

    for col in num_features:
        psi = calculate_psi_numeric(ref_df[col].to_numpy(), cur_df[col].to_numpy())
        ks_stat, ks_p = calculate_ks_test(ref_df[col].to_numpy(), cur_df[col].to_numpy())
        rows.append(
            {
                "feature": col,
                "type": "numerical",
                "psi": psi,
                "psi_status": classify_psi(psi),
                "ks_stat": ks_stat,
                "ks_p_value": ks_p,
            }
        )

    for col in cat_features:
        psi = calculate_psi_categorical(ref_df[col], cur_df[col])
        rows.append(
            {
                "feature": col,
                "type": "categorical",
                "psi": psi,
                "psi_status": classify_psi(psi),
                "ks_stat": None,
                "ks_p_value": None,
            }
        )

    if ref_scores is not None and cur_scores is not None:
        psi = calculate_psi_numeric(ref_scores, cur_scores)
        ks_stat, ks_p = calculate_ks_test(ref_scores, cur_scores)
        rows.append(
            {
                "feature": "prediction_score",
                "type": "model_score",
                "psi": psi,
                "psi_status": classify_psi(psi),
                "ks_stat": ks_stat,
                "ks_p_value": ks_p,
            }
        )

    rows.sort(key=lambda item: float(item["psi"]), reverse=True)
    return rows


def main() -> list[dict[str, object]]:
    df = validate_data(pl.read_parquet(DATA_PATH)).sort("created_at")
    test_split_idx = int(df.height * 0.8)
    val_split_idx = int(test_split_idx * 0.8)

    feature_cols = NUM_FEATURES + CAT_FEATURES
    ref_df = df.slice(0, val_split_idx).select(feature_cols).to_pandas()
    cur_df = df.slice(test_split_idx, df.height - test_split_idx).select(feature_cols).to_pandas()

    ref_scores = None
    cur_scores = None
    if MODEL_OUTPUT_PATH.exists():
        model = joblib.load(MODEL_OUTPUT_PATH)
        ref_scores = model.predict_proba(ref_df)[:, 1]
        cur_scores = model.predict_proba(cur_df)[:, 1]

    report = run_drift_report(
        ref_df=ref_df,
        cur_df=cur_df,
        ref_scores=ref_scores,
        cur_scores=cur_scores,
    )

    REPORT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Drift report saved to {REPORT_OUTPUT_PATH}")
    for row in report:
        ks_str = f"KS={row['ks_stat']:.4f} (p={row['ks_p_value']:.4f})" if row["ks_stat"] is not None else "KS=N/A"
        print(f"  {row['feature']:<24} PSI={row['psi']:.4f} [{row['psi_status']:<11}] {ks_str}")

    return report


if __name__ == "__main__":
    main()
