"""Tune, evaluate, explain and persist the engine condition model."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import (
    FIGURES_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    REPORTS_DIR,
    ROOT,
    SEED,
)
from src.engine.features import build_engine_features
from src.engine.schema import FEATURES

ENGINE_MODEL_PATH = MODELS_DIR / "engine_best.joblib"
ENGINE_METRICS_PATH = REPORTS_DIR / "engine_metrics.json"
ENGINE_BUILD_INFO_PATH = MODELS_DIR / "engine_build_info.json"

CV_FOLDS = 3
COLORS = {"Random Forest": "#6366f1", "Gradient Boosting": "#f59e0b", "HistGradientBoosting": "#10b981"}


def model_grids(seed: int = SEED) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    return {
        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced_subsample", n_jobs=-1, random_state=seed
            ),
            {
                "n_estimators": [200, 400],
                "max_depth": [None, 12],
                "min_samples_leaf": [1, 2],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=seed),
            {
                "n_estimators": [150, 300],
                "learning_rate": [0.03, 0.08],
                "max_depth": [2, 3],
            },
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                class_weight="balanced", l2_regularization=1.0, random_state=seed
            ),
            {
                "learning_rate": [0.03, 0.08],
                "max_iter": [200, 400],
                "max_leaf_nodes": [15, 31],
            },
        ),
    }


def _metrics(y: pd.Series, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y, predicted)), 4),
        "precision": round(float(precision_score(y, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(y, predicted, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
        "pr_auc": round(float(average_precision_score(y, prob)), 4),
        "brier": round(float(brier_score_loss(y, prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "support": {"healthy": int((y == 0).sum()), "faulty": int((y == 1).sum())},
    }


def _best_threshold(y: pd.Series, prob: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(precision[:-1]),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    return float(thresholds[int(np.argmax(f1))])


def _save(fig: plt.Figure, name: str) -> str:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return f"reports/figures/{name}"


def _figures(
    results: dict[str, Any],
    comparison: pd.DataFrame,
    y_val: pd.Series,
    prob: np.ndarray,
    threshold: float,
    X_val: pd.DataFrame,
) -> list[str]:
    figures: list[str] = []

    fig, ax = plt.subplots(figsize=(8, 4))
    positions = np.arange(len(comparison))
    ax.bar(positions - 0.18, comparison["CV ROC-AUC"], width=0.36, label="CV ROC-AUC", color="#6366f1")
    ax.bar(positions + 0.18, comparison["Validation ROC-AUC"], width=0.36, label="Validation ROC-AUC", color="#f59e0b")
    ax.set_xticks(positions, comparison["Model"], rotation=8)
    ax.set_ylim(0.5, 0.85)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Figure 6 — Tuned model comparison")
    ax.legend(loc="lower right")
    figures.append(_save(fig, "engine_06_model_comparison.png"))

    fpr, tpr, _ = roc_curve(y_val, prob)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(fpr, tpr, color="#6366f1", label=f"ROC (AUC = {roc_auc_score(y_val, prob):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_title("Figure 7 — ROC curve (validation)")
    ax.legend(loc="lower right")
    figures.append(_save(fig, "engine_07_roc_curve.png"))

    precision, recall, _ = precision_recall_curve(y_val, prob)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(recall, precision, color="#f59e0b", label=f"PR (AP = {average_precision_score(y_val, prob):.3f})")
    ax.axhline(y_val.mean(), linestyle="--", color="grey", label=f"Prevalence = {y_val.mean():.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Figure 8 — Precision–recall curve (validation)")
    ax.legend(loc="lower left")
    figures.append(_save(fig, "engine_08_pr_curve.png"))

    predicted = (prob >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_val, predicted, display_labels=["Healthy", "Faulty"], cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title(f"Figure 9 — Confusion matrix at {threshold:.2f}")
    figures.append(_save(fig, "engine_09_confusion.png"))

    fraction, mean_predicted = calibration_curve(y_val, prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect")
    ax.plot(mean_predicted, fraction, marker="o", color="#ef4444", label="Model")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed faulty rate")
    ax.set_title("Figure 10 — Calibration (validation)")
    ax.legend(loc="upper left")
    figures.append(_save(fig, "engine_10_calibration.png"))

    importance = permutation_importance(
        results["selected_estimator"], X_val, y_val, scoring="roc_auc",
        n_repeats=5, random_state=SEED, n_jobs=-1,
    )
    order = np.argsort(importance.importances_mean)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh(np.array(FEATURES)[order], importance.importances_mean[order], color="#10b981")
    ax.set_xlabel("Mean ROC-AUC drop when permuted")
    ax.set_title("Figure 11 — Permutation importance (validation)")
    figures.append(_save(fig, "engine_11_importance.png"))

    return figures


def train_engine(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame | None = None,
) -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = build_engine_features(train)
    X_val, y_val = build_engine_features(validation)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    fitted: dict[str, Any] = {}
    searches: dict[str, GridSearchCV] = {}
    rows = []
    for name, (estimator, grid) in model_grids().items():
        search = GridSearchCV(
            estimator, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True
        )
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        searches[name] = search
        val_prob = search.best_estimator_.predict_proba(X_val)[:, 1]
        best_index = int(search.best_index_)
        folds = [
            round(float(search.cv_results_[f"split{fold}_test_score"][best_index]), 4)
            for fold in range(CV_FOLDS)
        ]
        rows.append(
            {
                "Model": name,
                "Candidates": len(search.cv_results_["params"]),
                "CV ROC-AUC": round(float(search.best_score_), 4),
                "CV std": round(float(search.cv_results_["std_test_score"][best_index]), 4),
                "Fold scores": folds,
                "Validation ROC-AUC": round(float(roc_auc_score(y_val, val_prob)), 4),
                "Validation F1": round(
                    float(f1_score(y_val, (val_prob >= 0.5).astype(int))), 4
                ),
                "Best params": search.best_params_,
            }
        )

    comparison = pd.DataFrame(rows).sort_values("Validation ROC-AUC", ascending=False)
    selected_name = str(comparison.iloc[0]["Model"])
    selected = fitted[selected_name]
    prob = selected.predict_proba(X_val)[:, 1]
    threshold = _best_threshold(y_val, prob)
    validation_metrics = _metrics(y_val, prob, threshold)

    joblib.dump(selected, ENGINE_MODEL_PATH)
    figures = _figures(
        {"selected_estimator": selected}, comparison, y_val, prob, threshold, X_val
    )

    test_metrics = None
    if test is not None:
        X_test, y_test = build_engine_features(test)
        test_prob = selected.predict_proba(X_test)[:, 1]
        test_metrics = _metrics(y_test, test_prob, threshold)

    metrics: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "stage": "engine-final",
        "dataset": "engine_data.csv",
        "rows": int(len(train) + len(validation) + (len(test) if test is not None else 0)),
        "features": FEATURES,
        "selected_model": selected_name,
        "selection_rule": "highest validation ROC-AUC; F1 used as context",
        "threshold": round(threshold, 4),
        "comparison": rows,
        "best_params": {name: fitted[name].get_params() for name in fitted},
        "validation": validation_metrics,
        "test": test_metrics,
        "figures": figures,
        "model_path": str(ENGINE_MODEL_PATH.relative_to(MODELS_DIR.parent)),
        "notes": [
            "1 = faulty, 0 = healthy, following the problem statement.",
            "Threshold chosen to maximise F1 on validation, then frozen.",
            "The test split is scored once and reported only in the final report.",
        ],
    }

    run_id = None
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=f"engine-{selected_name}") as run:
            run_id = run.info.run_id
            params = {
                f"best_{key}": str(value)
                for key, value in selected.get_params().items()
                if not callable(value)
            }
            params.update(
                {
                    "selected_model": selected_name,
                    "features": len(FEATURES),
                    "threshold": round(threshold, 4),
                    "cv_folds": CV_FOLDS,
                    "candidates": sum(row["Candidates"] for row in rows),
                }
            )

            # Log every candidate's parameters and CV score, not just the winner.
            for name, search in searches.items():
                slug = name.lower().replace(" ", "_")
                params[f"{slug}_grid"] = json.dumps(search.param_grid, default=str)
                for index, candidate in enumerate(search.cv_results_["params"]):
                    prefix = f"{slug}_c{index}"
                    params[f"{prefix}_params"] = json.dumps(candidate, default=str)
                    mlflow.log_metric(
                        f"{prefix}_cv_roc_auc",
                        float(search.cv_results_["mean_test_score"][index]),
                    )

            mlflow.log_params(params)
            mlflow.log_metrics(
                {
                    "validation_roc_auc": validation_metrics["roc_auc"],
                    "validation_pr_auc": validation_metrics["pr_auc"],
                    "validation_f1": validation_metrics["f1"],
                    "validation_accuracy": validation_metrics["accuracy"],
                    "validation_brier": validation_metrics["brier"],
                }
            )
            mlflow.log_artifact(str(ENGINE_MODEL_PATH))
            for figure in figures:
                mlflow.log_artifact(str(ROOT / figure))
            mlflow.log_dict({"comparison": rows}, "tuning_comparison.json")
    except Exception as exc:  # pragma: no cover
        print(f"MLflow logging skipped: {exc}")

    metrics["mlflow_run_id"] = run_id
    ENGINE_METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    # Small tracked file for the workflow's commit-back step; reports/ is gitignored.
    build_info = {
        "generated_at": metrics["generated_at"],
        "model": selected_name,
        "model_path": str(ENGINE_MODEL_PATH.relative_to(ROOT)),
        "mlflow_run_id": run_id,
        "threshold": metrics["threshold"],
        "validation_roc_auc": validation_metrics["roc_auc"],
        "validation_pr_auc": validation_metrics["pr_auc"],
        "validation_f1": validation_metrics["f1"],
        "features": len(FEATURES),
        "candidates": sum(row["Candidates"] for row in rows),
    }
    ENGINE_BUILD_INFO_PATH.write_text(json.dumps(build_info, indent=2), encoding="utf-8")
    return metrics
