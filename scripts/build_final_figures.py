"""Render final-report figures from the stored engine test metrics.

This script does not touch the test split: it only visualises numbers already
written by ``scripts/evaluate_engine_final.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402

from src.config import FIGURES_DIR, REPORTS_DIR  # noqa: E402

FINAL_PATH = REPORTS_DIR / "engine_final_metrics.json"
VAL_PATH = REPORTS_DIR / "engine_metrics.json"


def main() -> int:
    final = json.loads(FINAL_PATH.read_text(encoding="utf-8"))
    val = json.loads(VAL_PATH.read_text(encoding="utf-8"))

    cm = final["calibrated_model"]["confusion_matrix"]
    matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ConfusionMatrixDisplay(
        confusion_matrix=np.array(matrix), display_labels=["Healthy", "Faulty"]
    ).plot(cmap="Blues", colorbar=False, ax=ax, values_format=",d")
    ax.set_title("Figure 12 — Test confusion matrix (calibrated)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "engine_12_test_confusion.png", dpi=200)
    plt.close(fig)

    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"]
    vx = [val["validation"][key] for key in keys]
    tx = [final["calibrated_model"][key] for key in keys]
    pos = range(len(keys))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(pos, vx, marker="o", label="Validation", color="#6366f1")
    ax.plot(pos, tx, marker="s", label="Test", color="#f59e0b")
    ax.set_xticks(list(pos), keys, rotation=20)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Figure 13 — Validation versus test metrics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "engine_13_validation_test.png", dpi=200)
    plt.close(fig)

    print("Wrote engine_12_test_confusion.png and engine_13_validation_test.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
