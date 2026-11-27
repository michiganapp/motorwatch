"""Hyperparameter tuning for the failure detector.

The interim rubric asks for a model whose parameters are defined, tuned, logged
and saved.  Three tree ensembles from the approved list are tuned with a
stratified grid search on the *training* split only; the validation split ranks
the tuned candidates and the test split is never read here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import SEED

CV_FOLDS = 3


@dataclass
class TuningResult:
    name: str
    estimator: Any
    best_params: dict[str, Any]
    cv_pr_auc: float
    cv_std: float
    candidates: int
    fold_scores: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "best_params": self.best_params,
            "cv_pr_auc": round(self.cv_pr_auc, 4),
            "cv_std": round(self.cv_std, 4),
            "candidates": self.candidates,
            "fold_scores": [round(score, 4) for score in self.fold_scores],
        }


def model_grids(seed: int = SEED) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return the approved estimators and their tuning grids."""
    return {
        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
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
                class_weight="balanced",
                l2_regularization=1.0,
                random_state=seed,
            ),
            {
                "learning_rate": [0.03, 0.08],
                "max_iter": [200, 400],
                "max_leaf_nodes": [15, 31],
            },
        ),
    }


def tune_models(
    X: pd.DataFrame,
    y: pd.Series,
    seed: int = SEED,
    cv_folds: int = CV_FOLDS,
) -> list[TuningResult]:
    """Grid-search each approved estimator, scored by cross-validated PR-AUC."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    results: list[TuningResult] = []

    for name, (estimator, grid) in model_grids(seed).items():
        search = GridSearchCV(
            estimator,
            grid,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )
        search.fit(X, y)
        best_index = int(search.best_index_)
        results.append(
            TuningResult(
                name=name,
                estimator=search.best_estimator_,
                best_params=dict(search.best_params_),
                cv_pr_auc=float(search.best_score_),
                cv_std=float(
                    search.cv_results_["std_test_score"][best_index]
                ),
                candidates=int(len(search.cv_results_["params"])),
                fold_scores=[
                    float(search.cv_results_[f"split{i}_test_score"][best_index])
                    for i in range(cv_folds)
                ],
            )
        )
    return results


def validation_metrics(estimator: Any, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    prob = estimator.predict_proba(X)[:, 1]
    return {
        "pr_auc": round(float(average_precision_score(y, prob)), 4),
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
        "brier": round(float(brier_score_loss(y, prob)), 4),
    }


def select_best(
    results: list[TuningResult],
    validation: dict[str, dict[str, float]],
) -> TuningResult:
    """Rank by validation PR-AUC, then lower Brier, then lower complexity."""
    return max(
        results,
        key=lambda result: (
            validation[result.name]["pr_auc"],
            -validation[result.name]["brier"],
            -result.candidates,
        ),
    )


def tuned_frame(
    results: list[TuningResult],
    validation: dict[str, dict[str, float]],
) -> pd.DataFrame:
    rows = []
    for result in results:
        rows.append(
            {
                "Model": result.name,
                "Candidates": result.candidates,
                "CV PR-AUC": round(result.cv_pr_auc, 4),
                "CV std": round(result.cv_std, 4),
                "Validation PR-AUC": validation[result.name]["pr_auc"],
                "Validation ROC-AUC": validation[result.name]["roc_auc"],
                "Validation Brier": validation[result.name]["brier"],
            }
        )
    return pd.DataFrame(rows).sort_values("Validation PR-AUC", ascending=False)
