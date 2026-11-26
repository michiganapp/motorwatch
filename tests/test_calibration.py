"""Calibration and operating-threshold tests."""

from __future__ import annotations

import numpy as np

from src.models.calibration import (
    candidate_complexity,
    reliability_points,
    select_critical_threshold,
    select_threshold,
    threshold_curve,
)
from src.models.train_detection import _select_candidate


def test_threshold_meets_recall_target():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    prob = np.array([0.05, 0.10, 0.20, 0.35, 0.45, 0.60, 0.75, 0.90])
    result = select_threshold(y, prob, target_recall=0.80)
    predicted = (prob >= result["threshold"]).astype(int)
    assert predicted[y == 1].sum() / (y == 1).sum() >= 0.80
    assert result["method"] == "recall_target_best_precision"
    assert 0 <= result["precision"] <= 1
    assert 0 <= result["recall"] <= 1


def test_threshold_falls_back_when_target_unreachable():
    y = np.array([0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.3, 0.4])
    result = select_threshold(y, prob, target_recall=1.01)
    assert result["method"] == "fallback_best_f1"
    assert 0.3 <= result["threshold"] <= 0.4


def test_critical_threshold_is_not_below_alert():
    y = np.array([0, 0, 0, 1, 1, 1])
    prob = np.array([0.05, 0.2, 0.4, 0.7, 0.9, 0.99])
    alert = select_threshold(y, prob, target_recall=0.66)
    critical = select_critical_threshold(y, prob, alert["threshold"])
    assert critical["threshold"] >= alert["threshold"]


def test_reliability_points_cover_all_rows():
    y = np.array([0, 0, 1, 1, 1, 0])
    prob = np.array([0.1, 0.2, 0.6, 0.7, 0.9, 0.15])
    points = reliability_points(y, prob, n_bins=4)
    assert sum(point["count"] for point in points) == len(y)
    assert all(0 <= point["mean_predicted"] <= 1 for point in points)


def test_threshold_curve_recall_is_non_increasing():
    y = np.array([0, 0, 0, 1, 1, 1])
    prob = np.array([0.1, 0.2, 0.3, 0.6, 0.8, 0.9])
    rows = threshold_curve(y, prob, n_points=12)
    recalls = [row["recall"] for row in rows]
    assert all(later <= earlier + 1e-9 for earlier, later in zip(recalls, recalls[1:], strict=False))


def test_selection_prefers_pr_auc_then_brier():
    metrics = {
        "A": {"pr_auc": 0.90, "brier": 0.02},
        "B": {"pr_auc": 0.92, "brier": 0.05},
        "C": {"pr_auc": 0.92, "brier": 0.01},
    }
    assert _select_candidate(metrics) == "C"


def test_complexity_penalises_calibration():
    assert candidate_complexity("HistGradientBoosting") < candidate_complexity(
        "HistGradientBoosting + isotonic"
    )
