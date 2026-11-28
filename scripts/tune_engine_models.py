"""Tune, evaluate, track and save the engine condition model.

Usage:
    .venv/bin/python scripts/tune_engine_models.py

Reads the persisted splits from ``data/processed/engine/``, runs the explicit
grid search for Random Forest, Gradient Boosting and HistGradientBoosting, logs
the selected configuration to MLflow and writes
``reports/engine_metrics.json``. The frozen test split is **not** scored here;
final test evaluation belongs to the final report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import REPORTS_DIR  # noqa: E402
from src.engine.data import load_engine_splits  # noqa: E402
from src.engine.train import ENGINE_METRICS_PATH, train_engine  # noqa: E402


def main() -> int:
    splits = load_engine_splits()
    metrics = train_engine(splits["train"], splits["validation"])

    comparison = metrics["comparison"]
    print(f"{'model':22s} {'cands':>5s} {'cv roc':>8s} {'val roc':>8s} {'val f1':>8s}")
    for row in comparison:
        print(
            f"{row['Model']:22s} {row['Candidates']:5d} "
            f"{row['CV ROC-AUC']:8.4f} {row['Validation ROC-AUC']:8.4f} "
            f"{row['Validation F1']:8.4f}"
        )
    print("\nSelected:", metrics["selected_model"])
    print("Threshold:", metrics["threshold"])
    print("Validation:", json.dumps(metrics["validation"], indent=2))
    print("MLflow run:", metrics.get("mlflow_run_id"))
    print("Wrote", ENGINE_METRICS_PATH.relative_to(REPORTS_DIR.parent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
