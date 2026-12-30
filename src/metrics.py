from dataclasses import dataclass

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


@dataclass(frozen=True)
class CostConfig:
    """Business cost assumptions for checkout return-prevention interventions."""

    return_cost: float = 18.0
    soft_nudge_cost: float = 0.50
    soft_nudge_prevention_rate: float = 0.15
    hard_intervention_cost: float = 3.50
    hard_intervention_prevention_rate: float = 0.35

    @property
    def soft_break_even_prob(self) -> float:
        denom = self.return_cost * self.soft_nudge_prevention_rate
        return round(self.soft_nudge_cost / denom, 4) if denom > 0 else 1.0

    @property
    def hard_break_even_prob(self) -> float:
        denom = self.return_cost * self.hard_intervention_prevention_rate
        return round(self.hard_intervention_cost / denom, 4) if denom > 0 else 1.0


def evaluate_binary_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_config: CostConfig = CostConfig(),
    mode: str = "hard",
) -> dict[str, float | int]:
    """Evaluate classification & business net savings at a single probability threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true_arr == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true_arr == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true_arr == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true_arr == 1)))
    n_orders = len(y_true_arr)

    if mode == "soft":
        unit_cost = cost_config.soft_nudge_cost
        prevention_rate = cost_config.soft_nudge_prevention_rate
    else:
        unit_cost = cost_config.hard_intervention_cost
        prevention_rate = cost_config.hard_intervention_prevention_rate

    baseline_return_loss = (tp + fn) * cost_config.return_cost
    expected_prevented_loss = tp * cost_config.return_cost * prevention_rate
    total_intervention_cost = (tp + fp) * unit_cost
    net_savings = expected_prevented_loss - total_intervention_cost
    net_savings_per_order = net_savings / n_orders if n_orders > 0 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "flagged_count": tp + fp,
        "flagged_rate": round((tp + fp) / n_orders, 4) if n_orders > 0 else 0.0,
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "baseline_return_loss": round(float(baseline_return_loss), 2),
        "expected_prevented_loss": round(float(expected_prevented_loss), 2),
        "total_intervention_cost": round(float(total_intervention_cost), 2),
        "net_savings": round(float(net_savings), 2),
        "net_savings_per_order": round(float(net_savings_per_order), 4),
    }


def sweep_cost_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_config: CostConfig = CostConfig(),
    mode: str = "hard",
    thresholds: np.ndarray | None = None,
) -> list[dict[str, float | int]]:
    """Sweep probability thresholds and compute business metrics at each point."""
    grid = thresholds if thresholds is not None else np.linspace(0.05, 0.95, 91)
    return [
        evaluate_binary_threshold(
            y_true=y_true,
            y_prob=y_prob,
            threshold=float(t),
            cost_config=cost_config,
            mode=mode,
        )
        for t in grid
    ]


def find_optimal_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_config: CostConfig = CostConfig(),
    mode: str = "hard",
) -> dict[str, float | int]:
    """Return the threshold point maximizing expected net savings."""
    sweep = sweep_cost_thresholds(y_true, y_prob, cost_config=cost_config, mode=mode)
    return max(sweep, key=lambda row: (float(row["net_savings"]), -float(row["flagged_rate"])))


def evaluate_three_zone_policy(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    low_threshold: float,
    high_threshold: float,
    cost_config: CostConfig = CostConfig(),
) -> dict[str, object]:
    """Evaluate a 3-zone checkout decision policy: Approve / Soft Nudge / High-Friction."""
    if high_threshold < low_threshold:
        raise ValueError("high_threshold must be >= low_threshold")

    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    n_orders = len(y_true_arr)

    approve_mask = y_prob_arr < low_threshold
    soft_mask = (y_prob_arr >= low_threshold) & (y_prob_arr < high_threshold)
    hard_mask = y_prob_arr >= high_threshold

    def _zone_stats(mask: np.ndarray, unit_cost: float, prev_rate: float) -> dict[str, float | int]:
        count = int(np.sum(mask))
        returns = int(np.sum(y_true_arr[mask])) if count > 0 else 0
        intervention_cost = count * unit_cost
        prevented_loss = returns * cost_config.return_cost * prev_rate
        net = prevented_loss - intervention_cost
        return {
            "orders": count,
            "order_share": round(count / n_orders, 4) if n_orders > 0 else 0.0,
            "actual_returns": returns,
            "actual_return_rate": round(returns / count, 4) if count > 0 else 0.0,
            "intervention_cost": round(float(intervention_cost), 2),
            "expected_prevented_loss": round(float(prevented_loss), 2),
            "net_savings": round(float(net), 2),
        }

    approve = _zone_stats(approve_mask, 0.0, 0.0)
    soft = _zone_stats(
        soft_mask,
        cost_config.soft_nudge_cost,
        cost_config.soft_nudge_prevention_rate,
    )
    hard = _zone_stats(
        hard_mask,
        cost_config.hard_intervention_cost,
        cost_config.hard_intervention_prevention_rate,
    )

    total_intervention_cost = (
        float(approve["intervention_cost"])
        + float(soft["intervention_cost"])
        + float(hard["intervention_cost"])
    )
    total_prevented_loss = (
        float(approve["expected_prevented_loss"])
        + float(soft["expected_prevented_loss"])
        + float(hard["expected_prevented_loss"])
    )
    total_net_savings = total_prevented_loss - total_intervention_cost
    baseline_return_loss = int(np.sum(y_true_arr)) * cost_config.return_cost

    return {
        "low_threshold": round(float(low_threshold), 4),
        "high_threshold": round(float(high_threshold), 4),
        "soft_break_even_prob": cost_config.soft_break_even_prob,
        "hard_break_even_prob": cost_config.hard_break_even_prob,
        "total_orders": n_orders,
        "baseline_return_loss": round(float(baseline_return_loss), 2),
        "total_intervention_cost": round(float(total_intervention_cost), 2),
        "total_prevented_loss": round(float(total_prevented_loss), 2),
        "total_net_savings": round(float(total_net_savings), 2),
        "net_savings_per_order": round(float(total_net_savings / n_orders), 4) if n_orders > 0 else 0.0,
        "zones": {
            "approve": approve,
            "soft_nudge": soft,
            "hard_intervention": hard,
        },
    }
