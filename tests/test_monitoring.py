import numpy as np
import pandas as pd

from src.monitoring import (
    calculate_ks_test,
    calculate_psi_categorical,
    calculate_psi_numeric,
    classify_psi,
    run_drift_report,
)


def test_classify_psi_thresholds():
    assert classify_psi(0.02) == "Stable"
    assert classify_psi(0.15) == "Moderate"
    assert classify_psi(0.30) == "Significant"


def test_psi_numeric_detects_no_drift_and_large_shift():
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=50.0, scale=10.0, size=2000)
    same = rng.normal(loc=50.0, scale=10.0, size=2000)
    shifted = rng.normal(loc=80.0, scale=10.0, size=2000)

    psi_same = calculate_psi_numeric(ref, same)
    psi_shifted = calculate_psi_numeric(ref, shifted)

    assert psi_same < 0.10
    assert psi_shifted > 0.25


def test_psi_categorical_detects_shift():
    ref = pd.Series(["A"] * 500 + ["B"] * 500)
    same = pd.Series(["A"] * 490 + ["B"] * 510)
    shifted = pd.Series(["A"] * 50 + ["B"] * 950)

    assert calculate_psi_categorical(ref, same) < 0.05
    assert calculate_psi_categorical(ref, shifted) > 0.25


def test_ks_test_and_drift_report_structure():
    rng = np.random.default_rng(42)
    ref_df = pd.DataFrame(
        {
            "sale_price": rng.normal(50, 10, 500),
            "user_gender": ["F"] * 250 + ["M"] * 250,
        }
    )
    cur_df = pd.DataFrame(
        {
            "sale_price": rng.normal(75, 10, 500),
            "user_gender": ["F"] * 255 + ["M"] * 245,
        }
    )
    ks_stat, p_val = calculate_ks_test(ref_df["sale_price"].to_numpy(), cur_df["sale_price"].to_numpy())
    assert ks_stat > 0.5
    assert p_val < 0.01

    report = run_drift_report(
        ref_df=ref_df,
        cur_df=cur_df,
        num_features=["sale_price"],
        cat_features=["user_gender"],
        ref_scores=rng.uniform(0.2, 0.4, 500),
        cur_scores=rng.uniform(0.2, 0.4, 500),
    )
    assert len(report) == 3
    assert report[0]["feature"] == "sale_price"
    assert report[0]["psi_status"] == "Significant"
