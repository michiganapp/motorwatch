"""Score the frozen engine test split exactly once, for the final report.

Usage:
    .venv/bin/python scripts/evaluate_engine_final.py

The script verifies the test-split hash recorded at preparation time, applies
validation-fitted isotonic calibration, selects the operating point on validation
only, and evaluates the committed model on the test split. The result is written
to ``reports/engine_final_metrics.json``. Do not re-run this script after
changing the model: any second look must be documented in the report.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import IsotonicRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import REPORTS_DIR  # noqa: E402
from src.engine.data import (  # noqa: E402
    ENGINE_PROCESSED_DIR,
    _hash_rows,
    load_engine_splits,
)
from src.engine.features import build_engine_features  # noqa: E402
from src.engine.schema import FEATURES  # noqa: E402
from src.engine.train import ENGINE_MODEL_PATH, _metrics  # noqa: E402

METRICS_PATH = REPORTS_DIR / "engine_metrics.json"
FINAL_PATH = REPORTS_DIR / "engine_final_metrics.json"


def _best_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(precision[:-1]),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    return float(thresholds[int(np.argmax(f1))])


def main() -> int:
    splits = load_engine_splits()
    manifest = json.loads((ENGINE_PROCESSED_DIR / "split_manifest.json").read_text())
    expected = manifest["splits"]["test"]["sha256"]
    actual = _hash_rows(splits["test"])
    if expected != actual:
        raise SystemExit(f"Frozen test split changed: {expected} != {actual}")

    tuned = json.loads(METRICS_PATH.read_text())
    threshold = float(tuned["threshold"])
    model = joblib.load(ENGINE_MODEL_PATH)

    X_train, y_train = build_engine_features(splits["train"])
    X_val, y_val = build_engine_features(splits["validation"])
    X_test, y_test = build_engine_features(splits["test"])
    del X_train, y_train  # training rows are not needed for calibration

    raw_val = model.predict_proba(X_val)[:, 1]
    raw_test = model.predict_proba(X_test)[:, 1]

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(raw_val, y_val)
    cal_val = calibrator.predict(raw_val)
    cal_test = np.clip(calibrator.predict(raw_test), 0.0, 1.0)
    cal_threshold = _best_threshold(y_val.to_numpy(), cal_val)

    raw_metrics = _metrics(y_test, raw_test, threshold)
    cal_metrics = _metrics(y_test, cal_test, cal_threshold)
    tn, fp, fn, tp = confusion_matrix(
        y_test, (cal_test >= cal_threshold).astype(int), labels=[0, 1]
    ).ravel()

    result = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "dataset": "engine_data.csv",
        "stage": "engine-final-test",
        "evaluation_count": 1,
        "test_split_sha256": actual,
        "rows": {
            "train": len(splits["train"]),
            "validation": len(splits["validation"]),
            "test": len(splits["test"]),
        },
        "features": FEATURES,
        "model": tuned["selected_model"],
        "model_path": str(ENGINE_MODEL_PATH.relative_to(ROOT)),
        "mlflow_run_id": tuned.get("mlflow_run_id"),
        "calibration": {
            "method": "isotonic",
            "fitted_on": "validation",
            "validation_threshold": round(cal_threshold, 4),
        },
        "raw_model": {
            "threshold": threshold,
            "brier": round(float(brier_score_loss(y_test, raw_test)), 4),
            "log_loss": round(float(log_loss(y_test, raw_test)), 4),
            "metrics": raw_metrics,
        },
        "calibrated_model": {
            **cal_metrics,
            "log_loss": round(float(log_loss(y_test, cal_test)), 4),
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
            "baseline_brier": round(
                float(((y_test - y_test.mean()) ** 2).mean()), 4
            ),
        },
        "notes": [
            "Test split hash verified against the preparation manifest.",
            "Calibration and threshold were fitted on validation only.",
            "The test split was scored once; do not re-run after changing the model.",
        ],
    }
    FINAL_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("Test split hash verified:", actual[:16])
    print("Calibrated validation threshold:", round(cal_threshold, 4))
    print("\nCalibrated test metrics")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"):
        print(f"  {key:10s} {cal_metrics[key]}")
    print("  confusion ", result["calibrated_model"]["confusion_matrix"])
    print("Wrote", FINAL_PATH.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
