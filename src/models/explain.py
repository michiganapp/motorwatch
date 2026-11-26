"""SHAP explanations for the detection model.

The report needs two things:

* a global ranking of the features the model actually uses, and
* short, auditable top-3 explanations for individual readings.

SHAP values are in the model's log-odds space for HistGradientBoosting, so the
magnitudes are relative contributions rather than probabilities.
"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import DETECTION_FEATURES, FIGURES_DIR, SEED
from src.models.registry import build_models

POSITIVE_COLOR = "#e05a6f"
NEGATIVE_COLOR = "#3b82f6"


def fit_explanation_model(
    base_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    seed: int = SEED,
) -> Any:
    """Fit a base estimator on the full training split for SHAP only."""
    model = build_models(seed)[base_name]
    model.fit(X, y)
    return model


def build_explainer(model: Any) -> Any:
    return shap.TreeExplainer(model)


def _shap_matrix(explainer: Any, X: pd.DataFrame) -> np.ndarray:
    values = explainer.shap_values(X)
    if isinstance(values, list):  # some versions return one matrix per class
        values = values[-1]
    return np.asarray(values, dtype=float)


def global_importance(
    explainer: Any,
    X: pd.DataFrame,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Mean absolute SHAP value per feature, descending."""
    matrix = _shap_matrix(explainer, X)
    mean_abs = np.abs(matrix).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_n]
    return [
        {
            "feature": DETECTION_FEATURES[index],
            "mean_abs_shap": round(float(mean_abs[index]), 4),
        }
        for index in order
    ]


def explain_readings(
    explainer: Any,
    X: pd.DataFrame,
    row_indices: list[int],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Top-k signed SHAP contributions for selected rows of ``X``."""
    matrix = _shap_matrix(explainer, X.iloc[row_indices])
    explained: list[dict[str, Any]] = []
    for position, row_index in enumerate(row_indices):
        values = matrix[position]
        order = np.argsort(np.abs(values))[::-1][:top_k]
        contributions = []
        for feature_index in order:
            feature = DETECTION_FEATURES[feature_index]
            contribution = float(values[feature_index])
            contributions.append(
                {
                    "feature": feature,
                    "value": round(float(X.iloc[row_index][feature]), 4),
                    "shap": round(contribution, 4),
                    "direction": "increases" if contribution >= 0 else "decreases",
                }
            )
        explained.append(
            {
                "row": int(row_index),
                "top_features": contributions,
                "base_value_log_odds": round(float(np.ravel(explainer.expected_value)[0]), 4),
            }
        )
    return explained


def save_shap_figures(
    explainer: Any,
    X: pd.DataFrame,
    y_prob: np.ndarray,
    output_dir=FIGURES_DIR,
) -> list[str]:
    """Write the global summary and one local explanation figure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []

    importance = global_importance(explainer, X)
    importance = [item for item in importance if item["mean_abs_shap"] > 1e-8]
    names = [item["feature"] for item in importance][::-1]
    values = [item["mean_abs_shap"] for item in importance][::-1]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(names, values, color="#3b82f6")
    ax.set_xlabel("Mean |SHAP| (log-odds)")
    ax.set_title("Global feature importance — SHAP (validation)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "11_shap_summary.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(str(path.relative_to(path.parents[2])))

    # Local explanation for the highest-scored validation reading.
    row = int(np.argmax(y_prob))
    matrix = _shap_matrix(explainer, X.iloc[[row]])[0]
    order = np.argsort(np.abs(matrix))[::-1][:8]
    labels = [DETECTION_FEATURES[index] for index in order][::-1]
    contributions = [float(matrix[index]) for index in order][::-1]
    colors = [POSITIVE_COLOR if value >= 0 else NEGATIVE_COLOR for value in contributions]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(labels, contributions, color=colors)
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("SHAP contribution (log-odds) · red increases failure risk")
    ax.set_title(f"Local explanation — validation row {row}")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "12_shap_local_example.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(str(path.relative_to(path.parents[2])))

    return figures
