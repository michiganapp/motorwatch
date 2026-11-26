"""Train, calibrate and explain the failure-detection model.

Week 1 produced baseline rankers.  Week 2 turns the best one into a calibrated
probability model, chooses an operating threshold on validation, adds SHAP
explanations and records the run in local MLflow.  The test split is still
frozen for the final evaluation.
"""

from __future__ import annotations

import hashlib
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
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.config import (
    CALIBRATED_MODEL_PATH,
    DECISION_THRESHOLD,
    DETECTION_FEATURES,
    FIGURES_DIR,
    METRICS_PATH,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODEL_CARD_PATH,
    MODELS_DIR,
    RAW_DATA,
    ROOT,
    SEED,
    TARGET_RECALL,
)
from src.features.engineering import build_detection_features
from src.models.calibration import (
    build_calibration_candidates,
    candidate_complexity,
    reliability_points,
    select_critical_threshold,
    select_threshold,
    threshold_curve,
)
from src.models.explain import (
    build_explainer,
    explain_readings,
    fit_explanation_model,
    global_importance,
    save_shap_figures,
)
from src.models.registry import MODEL_COMPLEXITY, build_models  # noqa: F401  (re-export)

__all__ = [
    "MODEL_COMPLEXITY",
    "build_models",
    "cross_validate",
    "evaluate_predictions",
    "train_detection",
]


def _probabilities(model: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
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
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))), 4),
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
    results: dict[str, dict[str, list[float]]] = {name: {} for name in models}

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


def _feature_importance(
    model: Any,
    X: pd.DataFrame | None = None,
    y: pd.Series | None = None,
) -> list[dict[str, float]]:
    values: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "named_steps"):
        final = model.named_steps.get("model")
        if hasattr(final, "coef_"):
            values = np.abs(np.asarray(final.coef_[0], dtype=float))
    if values is None and X is not None and y is not None:
        # HistGradientBoosting has no built-in importances; use permutation.
        result = permutation_importance(
            model,
            X,
            y,
            scoring="average_precision",
            n_repeats=5,
            random_state=SEED,
            n_jobs=1,
        )
        values = np.asarray(result.importances_mean, dtype=float)
    if values is None:
        return []

    order = np.argsort(values)[::-1]
    return [
        {"feature": DETECTION_FEATURES[i], "importance": round(float(values[i]), 6)}
        for i in order[:15]
    ]


def _save_figures(
    selected_name: str,
    base_name: str,
    fitted: dict[str, Any],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv_summary: dict[str, dict[str, dict[str, float]]],
    operating: dict[str, float],
    critical: dict[str, float],
) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []

    # 1. PR curves on validation for the selected base family + dummy.
    fig, ax = plt.subplots(figsize=(7, 5))
    curve_names = [
        name
        for name in fitted
        if name == "Dummy (prior)" or name == base_name or name.startswith(f"{base_name} + ")
    ]
    for name in curve_names:
        prob = _probabilities(fitted[name], X_val)
        precision, recall, _ = precision_recall_curve(y_val, prob)
        ax.plot(recall, precision, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–recall curve (validation)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    path = FIGURES_DIR / "06_pr_curve_validation.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(str(path.relative_to(ROOT)))

    # 2. Confusion matrix at the chosen operating threshold.
    selected = fitted[selected_name]
    y_pred = (_probabilities(selected, X_val) >= operating["threshold"]).astype(int)
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Healthy", "Failure"])
    ax.set_yticks([0, 1], ["Healthy", "Failure"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix — {selected_name}\n(threshold {operating['threshold']:.3f})")
    for (row, col), value in np.ndenumerate(cm):
        ax.text(col, row, f"{value:,}", ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    path = FIGURES_DIR / "07_confusion_matrix_validation.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(str(path.relative_to(ROOT)))

    # 3. Feature importance for the selected base estimator.
    importance = _feature_importance(fitted[base_name], X_val, y_val)
    if importance:
        builtin = hasattr(fitted[base_name], "feature_importances_")
        fig, ax = plt.subplots(figsize=(8, 5))
        names = [item["feature"] for item in importance][::-1]
        values = [item["importance"] for item in importance][::-1]
        ax.barh(names, values, color="#3b82f6")
        ax.set_xlabel("Importance")
        label = "Feature importance" if builtin else "Permutation importance (validation)"
        ax.set_title(f"{label} — {base_name}")
        ax.grid(axis="x", alpha=0.3)
        path = FIGURES_DIR / "08_feature_importance.png"
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        figures.append(str(path.relative_to(ROOT)))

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
    figures.append(str(path.relative_to(ROOT)))

    # 5. Reliability diagram + score distribution for the selected model.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect")
    for label in ("uncalibrated", "sigmoid", "isotonic"):
        name = base_name if label == "uncalibrated" else f"{base_name} + {label}"
        if name not in fitted:
            continue
        prob = _probabilities(fitted[name], X_val)
        fraction_pos, mean_pred = calibration_curve(
            y_val, prob, n_bins=8, strategy="uniform"
        )
        ax.plot(mean_pred, fraction_pos, marker="o", markersize=4, label=label)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed failure rate")
    ax.set_title("Reliability (validation)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    selected_prob = _probabilities(selected, X_val)
    y_array = np.asarray(y_val).astype(int)
    bins = np.linspace(0, 1, 21)
    ax.hist(
        selected_prob[y_array == 0],
        bins=bins,
        alpha=0.7,
        label="Healthy",
        color="#3b82f6",
    )
    ax.hist(
        selected_prob[y_array == 1],
        bins=bins,
        alpha=0.7,
        label="Failure",
        color="#e05a6f",
    )
    ax.set_yscale("log")
    ax.axvline(operating["threshold"], color="#e05a6f", linestyle="--", label="decision")
    ax.axvline(critical["threshold"], color="#f0a020", linestyle=":", label="critical")
    ax.set_xlabel("Calibrated probability")
    ax.set_ylabel("Readings (log scale)")
    ax.set_title("Score distribution by class")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    path = FIGURES_DIR / "10_calibration_validation.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(str(path.relative_to(ROOT)))

    # 6. Threshold trade-off with the chosen operating points.
    prob = _probabilities(selected, X_val)
    rows = threshold_curve(y_val, prob)
    thresholds = [row["threshold"] for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for metric in ("precision", "recall", "f1"):
        ax.plot(thresholds, [row[metric] for row in rows], label=metric)
    ax.axvline(operating["threshold"], color="#e05a6f", linestyle="--", label="decision")
    ax.axvline(critical["threshold"], color="#f0a020", linestyle=":", label="critical")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Threshold trade-off (validation)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    path = FIGURES_DIR / "13_threshold_tradeoff.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(str(path.relative_to(ROOT)))

    return figures


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unversioned"


def _select_candidate(validation_metrics: dict[str, dict[str, Any]]) -> str:
    """Highest validation PR-AUC, then lower Brier, then simpler model."""
    return min(
        validation_metrics,
        key=lambda name: (
            -validation_metrics[name]["pr_auc"],
            validation_metrics[name]["brier"],
            candidate_complexity(name),
        ),
    )


def _log_to_mlflow(
    metrics: dict[str, Any],
    model_card: dict[str, Any],
    model_path: Path,
    figures: list[str],
) -> str | None:
    """Log the run locally; never let tracking failure break the build."""
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        validation = metrics["validation"][metrics["selected_model"]]
        operating = metrics["operating_point"]
        with mlflow.start_run(run_name=metrics["selected_model"]) as run:
            run_id = run.info.run_id
            metrics["mlflow_run_id"] = run_id
            model_card["mlflow_run_id"] = run_id
            METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            MODEL_CARD_PATH.write_text(json.dumps(model_card, indent=2), encoding="utf-8")

            mlflow.log_params(
                {
                    "selected_model": metrics["selected_model"],
                    "base_model": metrics["base_model"],
                    "calibration": metrics["calibration"]["method"],
                    "calibration_cv": metrics["calibration"]["cv_folds"],
                    "decision_threshold": operating["decision_threshold"],
                    "critical_threshold": operating["critical_threshold"],
                    "target_recall": operating["target_recall"],
                    "seed": SEED,
                    "features": len(DETECTION_FEATURES),
                }
            )
            mlflow.log_metrics(
                {
                    "pr_auc": validation["pr_auc"],
                    "roc_auc": validation["roc_auc"],
                    "precision": validation["precision"],
                    "recall": validation["recall"],
                    "f1": validation["f1"],
                    "brier": validation["brier"],
                    "log_loss": validation["log_loss"],
                    "threshold": operating["decision_threshold"],
                    "critical_threshold": operating["critical_threshold"],
                }
            )
            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(MODEL_CARD_PATH))
            mlflow.log_artifact(str(METRICS_PATH))
            for figure in figures:
                mlflow.log_artifact(str(ROOT / figure))
        return run_id
    except Exception as exc:  # pragma: no cover - depends on local MLflow state
        print(f"  MLflow logging skipped: {exc}")
        return None


def train_detection(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    dataset_summary: dict[str, Any],
    split_summary: dict[str, Any],
) -> dict[str, Any]:
    """Calibrate, select an operating point, explain and persist the model."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = build_detection_features(train)
    X_val, y_val = build_detection_features(validation)

    print("Running stratified 5-fold CV on the training split (context)...")
    cv_summary = cross_validate(build_models(), X_train, y_train)

    print("Fitting calibration candidates and scoring validation...")
    candidates = build_calibration_candidates()
    validation_metrics: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Any] = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        prob = _probabilities(model, X_val)
        validation_metrics[name] = evaluate_predictions(y_val, prob)
        fitted[name] = model
        print(
            f"  {name:34s} PR-AUC {validation_metrics[name]['pr_auc']:.4f} · "
            f"Brier {validation_metrics[name]['brier']:.4f} · "
            f"log-loss {validation_metrics[name]['log_loss']:.4f}"
        )

    selected_name = _select_candidate(validation_metrics)
    base_name = selected_name.split(" + ")[0]
    method = selected_name.split(" + ")[1] if " + " in selected_name else "uncalibrated"
    selected_model = fitted[selected_name]
    selected_prob = _probabilities(selected_model, X_val)

    operating = select_threshold(y_val, selected_prob, target_recall=TARGET_RECALL)
    critical = select_critical_threshold(
        y_val,
        selected_prob,
        decision_threshold=operating["threshold"],
    )
    final_validation = evaluate_predictions(y_val, selected_prob, operating["threshold"])

    print(f"  selected: {selected_name}")
    print(
        f"  operating threshold {operating['threshold']:.3f} → "
        f"precision {operating['precision']:.3f} · recall {operating['recall']:.3f}"
    )
    print(
        f"  critical threshold {critical['threshold']:.3f} "
        f"(precision {critical['precision']:.3f})"
    )

    joblib.dump(selected_model, CALIBRATED_MODEL_PATH)

    figures = _save_figures(
        selected_name,
        base_name,
        fitted,
        X_val,
        y_val,
        cv_summary,
        operating,
        critical,
    )

    print("Computing SHAP explanations...")
    explanation_model = fit_explanation_model(base_name, X_train, y_train)
    explainer = build_explainer(explanation_model)
    shap_global = global_importance(explainer, X_val)
    figures.extend(save_shap_figures(explainer, X_val, selected_prob))

    # Explain the highest-risk reading, a false negative and a low-risk reading.
    indices = [int(np.argmax(selected_prob))]
    missed = np.where((y_val.to_numpy() == 1) & (selected_prob < operating["threshold"]))[0]
    if len(missed):
        indices.append(int(missed[0]))
    indices.append(int(np.argmin(selected_prob)))
    shap_examples = explain_readings(explainer, X_val, indices, top_k=3)

    metrics: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "stage": "week2-calibrated",
        "dataset": dataset_summary,
        "split": split_summary,
        "cv": cv_summary,
        "validation": validation_metrics,
        "selected_model": selected_name,
        "base_model": base_name,
        "selection_rule": "highest validation PR-AUC; lower Brier; simpler model",
        "calibration": {
            "method": method,
            "cv_folds": 0 if method == "uncalibrated" else 5,
            "candidates": {
                name: {
                    "pr_auc": value["pr_auc"],
                    "brier": value["brier"],
                    "log_loss": value["log_loss"],
                }
                for name, value in validation_metrics.items()
            },
        },
        "operating_point": {
            "decision_threshold": operating["threshold"],
            "warning_threshold": operating["threshold"],
            "critical_threshold": critical["threshold"],
            "target_recall": operating["target_recall"],
            "validation_precision": operating["precision"],
            "validation_recall": operating["recall"],
            "selection_method": operating["method"],
            "critical_method": critical["method"],
        },
        "decision_threshold": operating["threshold"],
        "validation_at_threshold": final_validation,
        "feature_importance": _feature_importance(fitted[base_name], X_val, y_val),
        "shap": {
            "method": "TreeSHAP (log-odds space)",
            "global_top": shap_global,
            "examples": shap_examples,
            "note": "SHAP is computed on a base estimator refit on the full training split.",
        },
        "reliability": reliability_points(y_val, selected_prob),
        "figures": figures,
        "test_set_touched": False,
        "notes": [
            "Validation selects the calibration method, operating threshold and critical band.",
            "The test split remains frozen for the final evaluation.",
            "AI4I labels are generated from deterministic rules, so high scores are expected.",
            "Risk bands are demo policy values, not clinical or safety limits.",
        ],
    }

    model_card = {
        "name": "MotorWatch detection model",
        "version": "0.2.0-calibrated",
        "stage": "week2-calibrated",
        "trained_at": metrics["generated_at"],
        "git_sha": _git_sha(),
        "data": {
            "source": "AI4I 2020 Predictive Maintenance Dataset (UCI)",
            "licence": "CC BY 4.0",
            "rows": dataset_summary["rows"],
            "failure_rate": dataset_summary["failure_rate"],
            "sha256": _sha256(RAW_DATA),
            "split_manifest": split_summary,
        },
        "target": "Machine failure (binary)",
        "features": DETECTION_FEATURES,
        "selected_model": selected_name,
        "base_model": base_name,
        "calibration": {
            "method": method,
            "cv_folds": 0 if method == "uncalibrated" else 5,
        },
        "operating_point": metrics["operating_point"],
        "metrics": {
            "cv": cv_summary[base_name],
            "validation_at_threshold": final_validation,
        },
        "evaluation_protocol": [
            "Stratified 70/15/15 split, seed 42.",
            "Model family compared with 5-fold CV on the training split (Week 1).",
            "Calibration method, threshold and critical band selected on validation.",
            "Test split held out for the final evaluation.",
        ],
        "intended_use": "Failure detection on AI4I-style sensor readings; teaching/demo only.",
        "limitations": [
            "AI4I has no time dimension; this model does not predict future failure timing.",
            "Labels are generated from deterministic rules on the same sensors.",
            "No real plant validation has been performed.",
            "The test set has not yet been used.",
            "Probability calibration is validated on 51 positive validation readings only.",
        ],
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    MODEL_CARD_PATH.write_text(json.dumps(model_card, indent=2), encoding="utf-8")

    print("Logging run to local MLflow...")
    run_id = _log_to_mlflow(metrics, model_card, CALIBRATED_MODEL_PATH, figures)
    if run_id:
        print(f"  mlflow run: {run_id}")

    return metrics
