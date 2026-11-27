"""Tune, evaluate, log and save the interim detection model.

Reads the persisted train/validation splits (the workflow artifact produced by
``scripts/prepare_data.py``), grid-searches three approved tree ensembles, logs
every tuned parameter and metric to MLflow, and saves the best model so the
pipeline can commit it.  The frozen test split is not touched.

Usage:
    .venv/bin/python scripts/tune_models.py
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    TUNED_MODEL_PATH,
    TUNING_RESULTS_PATH,
)
from src.data.load import load_splits  # noqa: E402
from src.features.engineering import build_detection_features  # noqa: E402
from src.models.tuning import (  # noqa: E402
    select_best,
    tune_models,
    tuned_frame,
    validation_metrics,
)


def main() -> int:
    print("=" * 74)
    print("MotorWatch — model tuning and experimentation tracking")
    print("=" * 74)

    splits = load_splits()
    X_train, y_train = build_detection_features(splits["train"])
    X_val, y_val = build_detection_features(splits["validation"])
    print(f"\nTrain      : {X_train.shape[0]:,} rows × {X_train.shape[1]} features")
    print(f"Validation : {X_val.shape[0]:,} rows")

    print("\nGrid search (3-fold stratified CV, scored by PR-AUC)…")
    results = tune_models(X_train, y_train)
    validation = {
        result.name: validation_metrics(result.estimator, X_val, y_val)
        for result in results
    }
    table = tuned_frame(results, validation)
    print("\n" + table.to_string(index=False))

    best = select_best(results, validation)
    print(f"\nSelected   : {best.name}")
    print(f"Parameters : {best.best_params}")
    print(f"Validation : {validation[best.name]}")

    TUNED_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best.estimator, TUNED_MODEL_PATH)
    print(f"\nSaved model: {TUNED_MODEL_PATH.relative_to(ROOT)}")

    run_id = None
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name="interim-hyperparameter-tuning") as run:
            run_id = run.info.run_id
            mlflow.set_tags({"stage": "interim-tuning", "rubric": "model-building"})
            mlflow.log_params(
                {
                    **{f"best_{key}": value for key, value in best.best_params.items()},
                    "selected_model": best.name,
                    "cv_folds": 3,
                    "candidates_evaluated": sum(r.candidates for r in results),
                    "features": X_train.shape[1],
                    "train_rows": len(X_train),
                }
            )
            for result in results:
                prefix = result.name.lower().replace(" ", "_")
                mlflow.log_metrics(
                    {
                        f"{prefix}_cv_pr_auc": result.cv_pr_auc,
                        f"{prefix}_validation_pr_auc": validation[result.name]["pr_auc"],
                        f"{prefix}_validation_brier": validation[result.name]["brier"],
                    }
                )
            mlflow.log_metrics(
                {
                    "best_validation_pr_auc": validation[best.name]["pr_auc"],
                    "best_validation_roc_auc": validation[best.name]["roc_auc"],
                    "best_validation_brier": validation[best.name]["brier"],
                }
            )
            mlflow.log_artifact(str(TUNED_MODEL_PATH))
    except Exception as exc:  # pragma: no cover - depends on local MLflow state
        print(f"MLflow logging skipped: {exc}")

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "stage": "interim-tuning",
        "selection_rule": "highest validation PR-AUC, then lower Brier",
        "results": [result.as_dict() for result in results],
        "validation": validation,
        "selected_model": best.name,
        "best_params": best.best_params,
        "model_path": str(TUNED_MODEL_PATH.relative_to(ROOT)),
        "mlflow_run_id": run_id,
        "test_split_used": False,
    }
    TUNING_RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Results    : {TUNING_RESULTS_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
