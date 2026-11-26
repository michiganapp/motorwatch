"""SHAP explanation tests on a small synthetic model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DETECTION_FEATURES
from src.models.explain import (
    build_explainer,
    explain_readings,
    fit_explanation_model,
    global_importance,
)


def _toy_data(n: int = 240, seed: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(DETECTION_FEATURES))), columns=DETECTION_FEATURES)
    # Make the label depend on torque and tool wear so SHAP has signal.
    logits = 2.0 * X["Torque [Nm]"] + 1.5 * X["Tool wear [min]"] - 3.0
    prob = 1 / (1 + np.exp(-logits))
    y = pd.Series((rng.random(n) < prob).astype(int), name="Machine failure")
    return X, y


def test_global_importance_is_ranked():
    X, y = _toy_data()
    model = fit_explanation_model("HistGradientBoosting", X, y)
    explainer = build_explainer(model)
    importance = global_importance(explainer, X, top_n=10)
    assert len(importance) == 10
    assert all(item["feature"] in DETECTION_FEATURES for item in importance)
    values = [item["mean_abs_shap"] for item in importance]
    assert values == sorted(values, reverse=True)
    assert values[0] > 0


def test_local_explanations_have_top_three_features():
    X, y = _toy_data()
    model = fit_explanation_model("HistGradientBoosting", X, y)
    explainer = build_explainer(model)
    explained = explain_readings(explainer, X, [0, 5], top_k=3)
    assert len(explained) == 2
    for item in explained:
        assert item["row"] in (0, 5)
        assert len(item["top_features"]) == 3
        for contribution in item["top_features"]:
            assert contribution["direction"] in ("increases", "decreases")
            assert contribution["feature"] in DETECTION_FEATURES
            assert isinstance(contribution["shap"], float)
