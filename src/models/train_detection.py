"""Train and compare baseline failure-detection models.

Week 1 scope: compare a small model family with stratified 5-fold CV on the
training split, select a candidate, and report validation metrics.  The test
split is never touched here.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    BASELINE_MODEL_PATH,
    DECISION_THRESHOLD,
    DETECTION_FEATURES,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_CARD_PATH,
    MODELS_DIR,
    SEED,
)
from src.features.engineering import build_detection_features

MODEL_COMPLEXITY = {
    "Dummy (prior)": 0,
    "Logistic Regression": 1,
    "Random Forest": 2,
    "HistGradientBoosting": 3,
}


def build_models(seed: int = SEED) -> dict[str, Any]:
    return {
        "Dummy (prior)": DummyClassifier(strategy="prior"),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2_000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=seed,
        ),
    }


def _probabilities(model: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    # DummyClassifier always has predict_proba, but keep a defensive fallback.
    return model.predict(X).astype(float)


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = DECISION_THRESHOLD,
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "support": {"negative": int((y_true == 0).sum()), "positive": int((y_true == 1).sum())},
    }


def cross_validate(
    models: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    seed: int = SEED,
    n_splits: int = 5,
) -> dict[str, dict[str, dict[str, float]]]:
    """Return mean/std of each metric across stratified folds."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    results: dict[str, dict[str, list[float]]] = {
        name: {} for name in models
    }

    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]
        for name, model in models.items():
            model.fit(X_train, y_train)
            prob = _probabilities(model, X_valid)
            metrics = evaluate_predictions(y_valid, prob)
            for metric in ("pr_auc", "roc_auc", "precision", "recall", "f1", "brier"):
                results[name].setdefault(metric, []).append(metrics[metric])
        print(f"  fold {fold}/{n_splits} complete")

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for name, metric_values in results.items():
        summary[name] = {
            metric: {
                "mean": round(float(np.mean(values)), 4),
                "std": round(float(np.std(values)), 4),
            }
            for metric, values in metric_values.items()
        }
    return summary


def _feature_importance(model: Any) -> list[dict[str, float]]:
    values: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif isinstance(model, Pipeline):
        final = model.named_steps.get("model")
        if hasattr(final, "coef_"):
            values = np.abs(np.asarray(final.coef_[0], dtype=float))
    if values is None:
        return []

    order = np.argsort(values)[::-1]
    return [
        {"feature": DETECTION_FEATURES[i], "importance": round(float(values[i]), 6)}
        for i in order[:15]
    ]


def _save_figures(
    selected_name: str,
    selected_model: Any,
    fitted_models: dict[str, Any],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv_summary: dict[str, dict[str, dict[str, float]]],
) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []

    # 1. PR curves on validation for every model (already fitted on train).
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, model in fitted_models.items():
        prob = _probabilities(model, X_val)
        precision, recall, _ = precision_recall_curve(y_val, prob)
        ax.plot(recall, precision, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–recall curve (validation)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    path = FIGURES_DIR / "06_pr_curve_validation.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(str(path.relative_to(path.parents[2])))

    # 2. Confusion matrix for the selected model.
    y_pred = (_probabilities(selected_model, X_val) >= DECISION_THRESHOLD).astype(int)
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Healthy", "Failure"])
    ax.set_yticks([0, 1], ["Healthy", "Failure"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix — {selected_name} (validation)")
    for (row, col), value in np.ndenumerate(cm):
        ax.text(col, row, f"{value:,}", ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    path = FIGURES_DIR / "07_confusion_matrix_validation.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(str(path.relative_to(path.parents[2])))

    # 3. Feature importance for the selected model.
    importance = _feature_importance(selected_model)
    if importance:
        fig, ax = plt.subplots(figsize=(8, 5))
        names = [item["feature"] for item in importance][::-1]
        values = [item["importance"] for item in importance][::-1]
        ax.barh(names, values, color="#3b82f6")
        ax.set_xlabel("Importance")
        ax.set_title(f"Feature importance — {selected_name}")
        ax.grid(axis="x", alpha=0.3)
        path = FIGURES_DIR / "08_feature_importance.png"
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        figures.append(str(path.relative_to(path.parents[2])))

    # 4. Model comparison by CV PR-AUC.
    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(cv_summary)
    means = [cv_summary[n]["pr_auc"]["mean"] for n in names]
    stds = [cv_summary[n]["pr_auc"]["std"] for n in names]
    ax.bar(names, means, yerr=stds, capsize=4, color="#0ea5e9")
    ax.set_ylabel("PR-AUC (CV mean ± std)")
    ax.set_title("Detection model comparison")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    path = FIGURES_DIR / "09_model_comparison.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(str(path.relative_to(path.parents[2])))

    # 5. Calibration curve for the selected model.
    prob = _probabilities(selected_model, X_val)
    fraction_pos, mean_pred = calibration_curve(y_val, prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect")
    ax.plot(mean_pred, fraction_pos, marker="o", label=selected_name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed failure rate")
    ax.set_title("Calibration (validation)")
    ax.legend()
    ax.grid(alpha=0.3)
    path = FIGURES_DIR / "10_calibration_validation.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(str(path.relative_to(path.parents[2])))

    return figures


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unversioned"


def train_detection(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    dataset_summary: dict[str, Any],
    split_summary: dict[str, Any],
) -> dict[str, Any]:
    """Run CV, select a model, evaluate on validation and persist artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = build_detection_features(train)
    X_val, y_val = build_detection_features(validation)

    models = build_models()
    print("Running stratified 5-fold CV on the training split...")
    cv_summary = cross_validate(models, X_train, y_train)

    print("Fitting on train and evaluating on validation...")
    validation_metrics: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Any] = {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        fitted[name] = model
        validation_metrics[name] = evaluate_predictions(
            y_val, _probabilities(model, X_val)
        )

    # Select by CV PR-AUC, preferring the simpler model when within 0.005.
    ranked = sorted(
        cv_summary,
        key=lambda name: (
            -cv_summary[name]["pr_auc"]["mean"],
            MODEL_COMPLEXITY.get(name, 99),
        ),
    )
    best = ranked[0]
    for candidate in ranked[1:]:
        if (
            cv_summary[best]["pr_auc"]["mean"]
            - cv_summary[candidate]["pr_auc"]["mean"]
            <= 0.005
            and MODEL_COMPLEXITY.get(candidate, 99)
            < MODEL_COMPLEXITY.get(best, 99)
        ):
            best = candidate
            break

    selected_model = fitted[best]
    joblib.dump(selected_model, BASELINE_MODEL_PATH)

    figures = _save_figures(
        best,
        selected_model,
        fitted,
        X_val,
        y_val,
        cv_summary,
    )

    metrics: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "stage": "week1-baseline",
        "dataset": dataset_summary,
        "split": split_summary,
        "cv": cv_summary,
        "validation": validation_metrics,
        "selected_model": best,
        "selection_rule": "highest CV PR-AUC; simpler model if within 0.005",
        "decision_threshold": DECISION_THRESHOLD,
        "feature_importance": _feature_importance(selected_model),
        "figures": figures,
        "test_set_touched": False,
        "notes": [
            "Validation only. The test set remains frozen for final evaluation.",
            "AI4I labels are generated from deterministic rules, so high scores are expected.",
            "Calibration and final threshold selection are Week 2 tasks.",
        ],
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    model_card = {
        "name": "MotorWatch detection baseline",
        "version": "0.1.0-baseline",
        "stage": "week1-baseline",
        "trained_at": metrics["generated_at"],
        "git_sha": _git_sha(),
        "data": {
            "source": "AI4I 2020 Predictive Maintenance Dataset (UCI)",
            "licence": "CC BY 4.0",
            "rows": dataset_summary["rows"],
            "failure_rate": dataset_summary["failure_rate"],
        },
        "target": "Machine failure (binary)",
        "features": DETECTION_FEATURES,
        "selected_model": best,
        "metrics": {
            "cv": cv_summary[best],
            "validation": validation_metrics[best],
        },
        "threshold": DECISION_THRESHOLD,
        "intended_use": "Failure detection on AI4I-style sensor readings; teaching/demo only.",
        "limitations": [
            "AI4I has no time dimension; this model does not predict future failure timing.",
            "Labels are generated from deterministic rules on the same sensors.",
            "No real plant validation has been performed.",
            "The test set has not yet been used.",
        ],
    }
    MODEL_CARD_PATH.write_text(json.dumps(model_card, indent=2), encoding="utf-8")

    return metrics
