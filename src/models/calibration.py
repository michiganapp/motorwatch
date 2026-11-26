"""Probability calibration and decision-threshold selection.

Week 2 scope: the base classifiers are already strong rankers, but their raw
scores are not probabilities.  We compare uncalibrated, Platt (sigmoid) and
isotonic calibration on the validation split, then choose an operating
threshold that meets the recall target with the best available precision.

The test split is never used here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_recall_curve

from src.config import CRITICAL_RECALL_FLOOR, SEED, TARGET_CRITICAL_PRECISION, TARGET_RECALL
from src.models.registry import MODEL_COMPLEXITY, build_models

CALIBRATION_METHODS: list[tuple[str, str | None]] = [
    ("uncalibrated", None),
    ("sigmoid", "sigmoid"),
    ("isotonic", "isotonic"),
]


def build_calibration_candidates(
    seed: int = SEED,
    base_names: tuple[str, ...] = ("Random Forest", "HistGradientBoosting"),
) -> dict[str, Any]:
    """Return ``name -> estimator`` for every base × calibration combination."""
    bases = build_models(seed)
    candidates: dict[str, Any] = {}
    for base_name in base_names:
        for label, method in CALIBRATION_METHODS:
            name = base_name if method is None else f"{base_name} + {label}"
            estimator = bases[base_name]
            if method is not None:
                estimator = CalibratedClassifierCV(
                    estimator,
                    method=method,
                    cv=5,
                    n_jobs=1,
                )
            candidates[name] = estimator
    return candidates


def candidate_complexity(name: str) -> int:
    """Complexity used only as a deterministic tie-break."""
    base = name.split(" + ")[0]
    penalty = 0 if " + " not in name else 1
    return MODEL_COMPLEXITY.get(base, 99) + penalty


def _curve(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # The final precision/recall point has no threshold; drop it for alignment.
    return precision[:-1], recall[:-1], thresholds


def select_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = TARGET_RECALL,
) -> dict[str, float]:
    """Lowest threshold that reaches ``target_recall`` at the best precision.

    Among thresholds that meet the recall target and share the best precision,
    the lowest threshold is chosen so the operating point has the largest
    safety margin (highest recall).
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    precision, recall, thresholds = _curve(y_true, y_prob)
    mask = recall >= target_recall

    if not mask.any():
        # Fallback: best F1 point, disclosed in the returned method.
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) > 0,
        )
        index = int(np.argmax(f1))
        method = "fallback_best_f1"
    else:
        best_precision = float(precision[mask].max())
        candidates = np.where(mask & np.isclose(precision, best_precision))[0]
        index = int(candidates[0])
        method = "recall_target_best_precision"

    return {
        "threshold": float(thresholds[index]),
        "precision": round(float(precision[index]), 4),
        "recall": round(float(recall[index]), 4),
        "target_recall": float(target_recall),
        "method": method,
    }


def select_critical_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    decision_threshold: float,
    target_precision: float = TARGET_CRITICAL_PRECISION,
    min_recall: float = CRITICAL_RECALL_FLOOR,
) -> dict[str, float]:
    """High-confidence band: precision target, with a minimum recall floor."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    precision, recall, thresholds = _curve(y_true, y_prob)
    mask = (precision >= target_precision) & (recall >= min_recall)

    if mask.any():
        # Highest threshold in the mask: most conservative high-precision point.
        index = int(np.where(mask)[0][-1])
        threshold = float(thresholds[index])
        method = "precision_target"
    else:
        threshold = min(0.99, decision_threshold + 0.20)
        method = "fallback_decision_plus_margin"

    # A critical band must sit above the alert band.
    threshold = max(threshold, decision_threshold)
    return {
        "threshold": float(threshold),
        "precision": round(float(precision[index]) if mask.any() else 0.0, 4),
        "recall": round(float(recall[index]) if mask.any() else 0.0, 4),
        "target_precision": float(target_precision),
        "min_recall": float(min_recall),
        "method": method,
    }


def reliability_points(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float]]:
    """Binned observed-vs-predicted points for a reliability diagram."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    points: list[dict[str, float]] = []
    for position, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        is_last = position == len(edges) - 2
        mask = (
            (y_prob >= low) & (y_prob <= high)
            if is_last
            else (y_prob >= low) & (y_prob < high)
        )
        if not mask.any():
            continue
        points.append(
            {
                "mean_predicted": round(float(y_prob[mask].mean()), 4),
                "observed": round(float(y_true[mask].mean()), 4),
                "count": int(mask.sum()),
            }
        )
    return points


def threshold_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_points: int = 100,
) -> list[dict[str, float]]:
    """Precision/recall/F1 over a threshold grid, for the trade-off figure."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    grid = np.unique(np.quantile(y_prob, np.linspace(0.01, 0.99, n_points)))
    rows: list[dict[str, float]] = []
    for threshold in grid:
        predicted = y_prob >= threshold
        tp = int(np.sum(predicted & (y_true == 1)))
        fp = int(np.sum(predicted & (y_true == 0)))
        fn = int(np.sum(~predicted & (y_true == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "threshold": round(float(threshold), 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )
    return rows
