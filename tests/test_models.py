"""Metric computation tests."""

from __future__ import annotations

import numpy as np

from src.models.train_detection import evaluate_predictions


def test_perfect_predictions():
    y = np.array([0, 0, 1, 1])
    prob = np.array([0.01, 0.02, 0.98, 0.99])
    metrics = evaluate_predictions(y, prob)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_all_negative_predictions():
    y = np.array([0, 0, 1, 1])
    prob = np.array([0.01, 0.02, 0.03, 0.04])
    metrics = evaluate_predictions(y, prob)
    assert metrics["recall"] == 0.0
    assert metrics["confusion_matrix"]["tp"] == 0
    assert metrics["confusion_matrix"]["fn"] == 2


def test_threshold_changes_confusion_matrix():
    y = np.array([0, 0, 1, 1])
    prob = np.array([0.1, 0.6, 0.4, 0.9])
    low = evaluate_predictions(y, prob, threshold=0.3)
    high = evaluate_predictions(y, prob, threshold=0.8)
    assert low["confusion_matrix"]["tp"] >= high["confusion_matrix"]["tp"]
    assert low["recall"] >= high["recall"]
