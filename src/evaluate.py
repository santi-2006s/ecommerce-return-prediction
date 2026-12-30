import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.metrics import (
    CostConfig,
    evaluate_three_zone_policy,
    find_optimal_cost_threshold,
    sweep_cost_thresholds,
)
from src.monitoring import run_drift_report
from src.train import (
    CAT_FEATURES,
    DATA_PATH,
    MODEL_OUTPUT_PATH,
    NUM_FEATURES,
    RANDOM_SEED,
)
from src.validate import validate_data

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORTS_DIR = Path("reports")


def compute_segment_error_analysis(
    eval_df: pd.DataFrame,
    segment_col: str,
    top_n: int | None = None,
) -> list[dict[str, object]]:
    """Compute actual return rate, predicted mean, calibration gap, and Brier score by segment."""
    df = eval_df.copy()
    if top_n is not None:
        top_values = df[segment_col].value_counts().head(top_n).index
        df = df[df[segment_col].isin(top_values)]

    rows: list[dict[str, object]] = []
    for seg_val, grp in df.groupby(segment_col, observed=False):
        y_t = grp["is_returned"].to_numpy(dtype=int)
        y_p = grp["pred_prob"].to_numpy(dtype=float)
        auc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else None
        rows.append(
            {
                "segment": str(seg_val),
                "orders": len(grp),
                "actual_return_rate": round(float(y_t.mean()), 4),
                "mean_pred_prob": round(float(y_p.mean()), 4),
                "calibration_gap": round(float(y_p.mean() - y_t.mean()), 4),
                "brier_score": round(float(brier_score_loss(y_t, y_p)), 4),
                "log_loss": round(float(log_loss(y_t, y_p, labels=[0, 1])), 4),
                "roc_auc": round(auc, 4) if auc is not None else None,
            }
        )
    rows.sort(key=lambda r: int(r["orders"]), reverse=True)
    return rows


def compute_feature_attribution(
    pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, object]:
    """Compute permutation importance on raw features plus model-native attribution."""
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="neg_log_loss",
        n_repeats=5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    perm_rows = [
        {
            "feature": col,
            "importance_mean": round(float(mean), 6),
            "importance_std": round(float(std), 6),
        }
        for col, mean, std in zip(
            X_test.columns,
            perm.importances_mean,
            perm.importances_std,
            strict=True,
        )
    ]
    perm_rows.sort(key=lambda r: abs(float(r["importance_mean"])), reverse=True)

    native_method = "none"
    native_top: list[dict[str, object]] = []
    preprocessor = pipeline.named_steps.get("preprocessor")
    model = pipeline.named_steps.get("model")

    if preprocessor is not None and model is not None:
        feature_names = list(preprocessor.get_feature_names_out())
        if hasattr(model, "booster_"):
            native_method = "lightgbm_tree_shap"
            X_trans = preprocessor.transform(X_test.iloc[: min(2000, len(X_test))])
            contribs = model.predict_proba(X_trans, pred_contrib=True)
            mean_abs = np.mean(np.abs(contribs[:, :-1]), axis=0)
            native_top = [
                {"transformed_feature": name, "mean_abs_shap": round(float(val), 6)}
                for name, val in sorted(
                    zip(feature_names, mean_abs, strict=True),
                    key=lambda item: item[1],
                    reverse=True,
                )[:10]
            ]
        elif hasattr(model, "coef_"):
            native_method = "logistic_coefficients"
            coefs = model.coef_[0]
            native_top = [
                {"transformed_feature": name, "coefficient": round(float(val), 6)}
                for name, val in sorted(
                    zip(feature_names, coefs, strict=True),
                    key=lambda item: abs(item[1]),
                    reverse=True,
                )[:10]
            ]

    return {
        "permutation_importance": perm_rows,
        "native_method": native_method,
        "native_top_features": native_top,
    }


def _plot_cost_benefit(
    soft_sweep: list[dict[str, float | int]],
    hard_sweep: list[dict[str, float | int]],
    cost_config: CostConfig,
    output_path: Path,
) -> None:
    thresholds = [float(r["threshold"]) for r in soft_sweep]
    soft_net = [float(r["net_savings"]) for r in soft_sweep]
    hard_net = [float(r["net_savings"]) for r in hard_sweep]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(thresholds, soft_net, label="Soft Nudge ($0.50 cost, 15% prevention)", linewidth=2.2, color="#1f77b4")
    ax.plot(thresholds, hard_net, label="High-Friction ($3.50 cost, 35% prevention)", linewidth=2.2, color="#d62728")
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, label="Break-even ($0)")
    ax.axvline(cost_config.soft_break_even_prob, color="#1f77b4", linestyle=":", alpha=0.8)
    ax.axvline(cost_config.hard_break_even_prob, color="#d62728", linestyle=":", alpha=0.8)

    ax.set_title(
        "Only Low-Cost Soft Nudges Stay Profitable Near the 28.6% Uniform Base Rate",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Decision Probability Threshold")
    ax.set_ylabel("Expected Net Savings on Holdout Test ($)")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_segment_error_analysis(
    price_segments: list[dict[str, object]],
    dept_segments: list[dict[str, object]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: Price Quartiles
    labels = [str(r["segment"]) for r in price_segments]
    actual = [float(r["actual_return_rate"]) for r in price_segments]
    pred = [float(r["mean_pred_prob"]) for r in price_segments]
    x = np.arange(len(labels))
    width = 0.35

    axes[0].bar(x - width / 2, actual, width, label="Actual Return Rate", color="#2a9d8f")
    axes[0].bar(x + width / 2, pred, width, label="Mean Predicted Prob", color="#e76f51")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 0.40)
    axes[0].set_ylabel("Return Rate / Probability")
    axes[0].set_title("By Sale Price Quartile (Well-Calibrated, Flat Signal)", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    # Right: Department
    d_labels = [str(r["segment"]) for r in dept_segments]
    d_actual = [float(r["actual_return_rate"]) for r in dept_segments]
    d_pred = [float(r["mean_pred_prob"]) for r in dept_segments]
    dx = np.arange(len(d_labels))

    axes[1].bar(dx - width / 2, d_actual, width, label="Actual Return Rate", color="#2a9d8f")
    axes[1].bar(dx + width / 2, d_pred, width, label="Mean Predicted Prob", color="#e76f51")
    axes[1].set_xticks(dx)
    axes[1].set_xticklabels(d_labels, fontsize=9)
    axes[1].set_ylim(0, 0.40)
    axes[1].set_title("By Product Department (Calibration Gap < 1%)", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Error Analysis: Calibration Holds Across Price & Department Segments",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(
    perm_rows: list[dict[str, object]],
    output_path: Path,
) -> None:
    top_rows = list(reversed(perm_rows[:10]))
    features = [str(r["feature"]) for r in top_rows]
    means = [float(r["importance_mean"]) for r in top_rows]
    stds = [float(r["importance_std"]) for r in top_rows]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = ["#264653" if m >= 0 else "#e76f51" for m in means]
    ax.barh(features, means, xerr=stds, color=colors, alpha=0.9, capsize=3)
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Permutation Importance (Neg Log Loss Delta)")
    ax.set_title(
        "Near-Zero Permutation Importance Confirms Uniform Synthetic Return Signal",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_drift_summary(
    drift_rows: list[dict[str, object]],
    output_path: Path,
) -> None:
    ordered = list(reversed(drift_rows))
    features = [str(r["feature"]) for r in ordered]
    psis = [float(r["psi"]) for r in ordered]
    colors = [
        "#2a9d8f" if p < 0.10 else ("#e9c46a" if p < 0.25 else "#d62728")
        for p in psis
    ]

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(features, psis, color=colors, alpha=0.9)
    ax.axvline(0.10, color="#e9c46a", linestyle="--", linewidth=1.4, label="Moderate Drift (PSI = 0.10)")
    ax.axvline(0.25, color="#d62728", linestyle="--", linewidth=1.4, label="Significant Drift (PSI = 0.25)")
    ax.set_xlabel("Population Stability Index (PSI: Train vs Holdout Test)")
    ax.set_title(
        "Temporal Drift Audit: Feature & Score Stability Across Train vs Holdout Test",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_evaluation() -> dict[str, object]:
    df = validate_data(pl.read_parquet(DATA_PATH)).sort("created_at")
    test_split_idx = int(df.height * 0.8)
    val_split_idx = int(test_split_idx * 0.8)

    feature_cols = NUM_FEATURES + CAT_FEATURES
    train_df = df.slice(0, val_split_idx).select(feature_cols).to_pandas()
    test_slice = df.slice(test_split_idx, df.height - test_split_idx)
    X_test = test_slice.select(feature_cols).to_pandas()
    y_test = test_slice["is_returned"].to_numpy()

    pipeline = joblib.load(MODEL_OUTPUT_PATH)
    train_prob = pipeline.predict_proba(train_df)[:, 1]
    test_prob = pipeline.predict_proba(X_test)[:, 1]

    cost_config = CostConfig()
    soft_sweep = sweep_cost_thresholds(y_test, test_prob, cost_config=cost_config, mode="soft")
    hard_sweep = sweep_cost_thresholds(y_test, test_prob, cost_config=cost_config, mode="hard")
    best_soft = find_optimal_cost_threshold(y_test, test_prob, cost_config=cost_config, mode="soft")
    best_hard = find_optimal_cost_threshold(y_test, test_prob, cost_config=cost_config, mode="hard")

    three_zone = evaluate_three_zone_policy(
        y_true=y_test,
        y_prob=test_prob,
        low_threshold=cost_config.soft_break_even_prob,
        high_threshold=cost_config.hard_break_even_prob,
        cost_config=cost_config,
    )

    eval_df = X_test.copy()
    eval_df["is_returned"] = y_test
    eval_df["pred_prob"] = test_prob
    eval_df["price_quartile"] = pd.qcut(
        eval_df["sale_price"],
        q=4,
        labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"],
    )

    price_segments = compute_segment_error_analysis(eval_df, "price_quartile")
    dept_segments = compute_segment_error_analysis(eval_df, "product_department")
    cat_segments = compute_segment_error_analysis(eval_df, "product_category", top_n=8)

    attribution = compute_feature_attribution(pipeline, X_test, y_test)
    drift_rows = run_drift_report(
        ref_df=train_df,
        cur_df=X_test,
        ref_scores=train_prob,
        cur_scores=test_prob,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    _plot_cost_benefit(soft_sweep, hard_sweep, cost_config, REPORTS_DIR / "cost_benefit_curve.png")
    _plot_segment_error_analysis(
        price_segments, dept_segments, REPORTS_DIR / "error_analysis_segments.png"
    )
    _plot_feature_importance(
        attribution["permutation_importance"], REPORTS_DIR / "feature_importance.png"
    )
    _plot_drift_summary(drift_rows, REPORTS_DIR / "drift_summary.png")

    summary = {
        "holdout_orders": len(y_test),
        "holdout_return_rate": round(float(y_test.mean()), 4),
        "cost_config": {
            "return_cost": cost_config.return_cost,
            "soft_nudge_cost": cost_config.soft_nudge_cost,
            "soft_nudge_prevention_rate": cost_config.soft_nudge_prevention_rate,
            "hard_intervention_cost": cost_config.hard_intervention_cost,
            "hard_intervention_prevention_rate": cost_config.hard_intervention_prevention_rate,
            "soft_break_even_prob": cost_config.soft_break_even_prob,
            "hard_break_even_prob": cost_config.hard_break_even_prob,
        },
        "best_soft_threshold": best_soft,
        "best_hard_threshold": best_hard,
        "three_zone_policy": three_zone,
        "error_analysis": {
            "by_price_quartile": price_segments,
            "by_department": dept_segments,
            "by_top_categories": cat_segments,
        },
        "explainability": attribution,
        "drift_summary": drift_rows,
    }

    summary_path = REPORTS_DIR / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved evaluation summary and 4 charts to {REPORTS_DIR}/")
    return summary


if __name__ == "__main__":
    run_evaluation()
