import numpy as np
import pytest

from src.metrics import (
    CostConfig,
    evaluate_binary_threshold,
    evaluate_three_zone_policy,
    find_optimal_cost_threshold,
)


def test_cost_config_break_even_probabilities():
    cfg = CostConfig(
        return_cost=20.0,
        soft_nudge_cost=0.50,
        soft_nudge_prevention_rate=0.10,
        hard_intervention_cost=4.00,
        hard_intervention_prevention_rate=0.40,
    )
    assert cfg.soft_break_even_prob == pytest.approx(0.25)
    assert cfg.hard_break_even_prob == pytest.approx(0.50)


def test_evaluate_binary_threshold_net_savings_math():
    y_true = np.array([1, 1, 0, 0])
    y_prob = np.array([0.8, 0.6, 0.7, 0.1])
    cfg = CostConfig(
        return_cost=20.0,
        hard_intervention_cost=2.0,
        hard_intervention_prevention_rate=0.5,
    )
    # At threshold 0.5: flagged = 3 (TP=2, FP=1)
    # Prevented loss = 2 * 20 * 0.5 = 20.0; cost = 3 * 2.0 = 6.0; net = 14.0
    res = evaluate_binary_threshold(y_true, y_prob, threshold=0.5, cost_config=cfg, mode="hard")
    assert res["tp"] == 2
    assert res["fp"] == 1
    assert res["expected_prevented_loss"] == 20.0
    assert res["total_intervention_cost"] == 6.0
    assert res["net_savings"] == 14.0


def test_find_optimal_cost_threshold_avoids_unprofitable_flags():
    y_true = np.array([0, 0, 0, 0, 1])
    y_prob = np.array([0.2, 0.25, 0.3, 0.35, 0.9])
    cfg = CostConfig(
        return_cost=10.0,
        hard_intervention_cost=5.0,
        hard_intervention_prevention_rate=0.5,
    )
    best = find_optimal_cost_threshold(y_true, y_prob, cost_config=cfg, mode="hard")
    assert float(best["net_savings"]) >= 0.0
    assert float(best["threshold"]) > 0.35


def test_evaluate_three_zone_policy_partitions_all_orders():
    y_true = np.array([0, 0, 1, 1, 1])
    y_prob = np.array([0.10, 0.25, 0.30, 0.60, 0.80])
    cfg = CostConfig()
    report = evaluate_three_zone_policy(
        y_true, y_prob, low_threshold=0.20, high_threshold=0.55, cost_config=cfg
    )
    zones = report["zones"]
    total_partitioned = (
        zones["approve"]["orders"]
        + zones["soft_nudge"]["orders"]
        + zones["hard_intervention"]["orders"]
    )
    assert total_partitioned == 5
    assert zones["approve"]["orders"] == 1
    assert zones["soft_nudge"]["orders"] == 2
    assert zones["hard_intervention"]["orders"] == 2


def test_evaluate_three_zone_policy_rejects_inverted_thresholds():
    with pytest.raises(ValueError, match="high_threshold"):
        evaluate_three_zone_policy(
            np.array([0, 1]), np.array([0.2, 0.8]), low_threshold=0.6, high_threshold=0.4
        )
