"""Final, one-time evaluation on the frozen AI4I test split.

This is the **only** script allowed to read ``data/processed/test.csv`` for
metrics.  It is intentionally separate from ``build_all.py`` so the test set
cannot be touched during development or threshold tuning.

Usage:
    .venv/bin/python scripts/evaluate_final.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.explain import build_explanation, quality_report  # noqa: E402
from src.config import (  # noqa: E402
    CALIBRATED_MODEL_PATH,
    DETECTION_FEATURES,
    FAILURE_MODES,
    METRICS_PATH,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    PROCESSED_DIR,
    SEED,
    SIM_METRICS_PATH,
    SPLIT_MANIFEST_PATH,
)
from src.features.engineering import (  # noqa: E402
    add_engineered_features,
    build_detection_features,
)
from src.monitoring.drift import drift_status, psi, retrain_gate  # noqa: E402

FINAL_METRICS_PATH = ROOT / "reports" / "final_metrics.json"


def _percentile(values: list[float], quantile: int) -> float:
    return round(float(np.percentile(values, quantile)), 3)


def _latency(model: Any, X: pd.DataFrame) -> dict[str, float]:
    single = X.iloc[[0]]
    samples: list[float] = []
    for _ in range(100):
        start = time.perf_counter()
        model.predict_proba(single)
        samples.append((time.perf_counter() - start) * 1000.0)

    batch: list[float] = []
    for _ in range(20):
        start = time.perf_counter()
        model.predict_proba(X)
        batch.append((time.perf_counter() - start) * 1000.0)

    return {
        "single_row_p50_ms": _percentile(samples, 50),
        "single_row_p95_ms": _percentile(samples, 95),
        "batch_1500_p50_ms": _percentile(batch, 50),
        "batch_1500_p95_ms": _percentile(batch, 95),
    }


def evaluate() -> dict[str, Any]:
    test = pd.read_csv(PROCESSED_DIR / "test.csv")
    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_hash = manifest["splits"]["test"]["udi_sha256"]
    actual_hash = hashlib.sha256(
        ",".join(str(value) for value in sorted(test["UDI"].tolist())).encode()
    ).hexdigest()
    if actual_hash != expected_hash:
        raise RuntimeError("Frozen test split hash mismatch — refusing to evaluate")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    threshold = float(metrics["operating_point"]["decision_threshold"])
    critical = float(metrics["operating_point"]["critical_threshold"])

    model = joblib.load(CALIBRATED_MODEL_PATH)
    X, y = build_detection_features(test)
    prob = model.predict_proba(X)[:, 1]
    predicted = (prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    curve_precision, curve_recall, _ = precision_recall_curve(y, prob)
    usable = curve_precision[:-1] >= 0.60
    recall_at_p60 = float(curve_recall[:-1][usable].max()) if usable.any() else 0.0

    per_mode: dict[str, Any] = {}
    for mode in FAILURE_MODES:
        mask = test[mode].astype(int) == 1
        if not mask.any():
            per_mode[mode] = {"support": 0}
            continue
        mode_y = y[mask].astype(int).to_numpy()
        mode_pred = predicted[mask.to_numpy()]
        per_mode[mode] = {
            "support": int(mask.sum()),
            "tp": int(((mode_pred == 1) & (mode_y == 1)).sum()),
            "recall": round(float(recall_score(mode_y, mode_pred, zero_division=0)), 4),
            "precision": round(
                float(precision_score(mode_y, mode_pred, zero_division=0)), 4
            ),
        }

    detection = {
        "evidence_tier": 1,
        "split": "AI4I test (frozen, evaluated once at final week)",
        "rows": int(len(test)),
        "positives": int(y.sum()),
        "threshold": round(threshold, 6),
        "critical_threshold": round(critical, 6),
        "pr_auc": round(float(average_precision_score(y, prob)), 4),
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
        "precision": round(float(precision_score(y, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(y, predicted, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y, prob)), 4),
        "log_loss": round(float(log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6))), 4),
        "recall_at_precision_0.60": round(recall_at_p60, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "per_failure_mode": per_mode,
    }

    # Drift on model inputs: AI4I train vs frozen test (Tier 1).
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    train_X, _ = build_detection_features(train)
    drift_features: dict[str, Any] = {}
    for feature in DETECTION_FEATURES:
        value = psi(train_X[feature], X[feature])
        drift_features[feature] = {"psi": round(value, 4), "status": drift_status(value)}

    # Drift on scores: AI4I validation vs simulated test stream (Tier 2 illustration).
    sim_drift: dict[str, Any] | None = None
    sim_path = PROCESSED_DIR / "simulated_readings.parquet"
    validation = pd.read_csv(PROCESSED_DIR / "validation.csv")
    val_X, _ = build_detection_features(validation)
    val_prob = model.predict_proba(val_X)[:, 1]
    if sim_path.exists():
        sim = pd.read_parquet(sim_path)
        sim_test = sim[sim["split"] == "test"].sample(
            n=min(5_000, len(sim)), random_state=SEED
        )
        sim_X = add_engineered_features(sim_test)[DETECTION_FEATURES]
        sim_prob = model.predict_proba(sim_X)[:, 1]
        value = psi(val_prob, sim_prob)
        sim_drift = {
            "note": "Tier 2 illustration: simulated scores differ from AI4I by construction.",
            "psi": round(value, 4),
            "status": drift_status(value),
            "reference": "AI4I validation scores",
            "current": "simulated test-run scores",
        }

    # Promotion gate replay using validation metrics only.
    candidates = metrics["calibration"]["candidates"]
    gate = retrain_gate(
        baseline={
            key: candidates["HistGradientBoosting + isotonic"][key]
            for key in ("pr_auc", "brier")
        },
        candidate={
            key: candidates["Random Forest"][key] for key in ("pr_auc", "brier")
        },
        approved=False,
    )

    # Agent quality: every explanation must be schema-valid and grounded.
    sim_metrics = (
        json.loads(SIM_METRICS_PATH.read_text(encoding="utf-8"))
        if SIM_METRICS_PATH.exists()
        else {}
    )
    detection_explanation = build_explanation(
        "What is the detector's test PR-AUC?",
        {"final": detection},
        tier=1,
        evidence_keys=[
            ("Test PR-AUC", "final.pr_auc"),
            ("Test recall", "final.recall"),
        ],
        limitations=["AI4I labels are rule-generated.", "Single dataset."],
    )
    sim_explanation = build_explanation(
        "How often did the warning model detect simulated failures?",
        sim_metrics,
        tier=2,
        evidence_keys=[
            ("Detection rate", "warning_model.events.detection_rate"),
            ("False alerts per motor-hour", "warning_model.events.false_alerts_per_motor_hour"),
        ],
        limitations=["Synthetic generator.", "Not field-validated."],
    )
    agent = {
        "explanation_count": 2,
        "schema_valid_rate": float(
            np.mean([detection_explanation["valid"], sim_explanation["valid"]])
        ),
        "grounded_rate": float(
            np.mean(
                [
                    quality_report(detection_explanation, {"final": detection})["grounded"],
                    quality_report(sim_explanation, sim_metrics)["grounded"],
                ]
            )
        ),
        "llm_permission_required": True,
        "llm_used": False,
        "fallback": "template",
        "examples": [detection_explanation, sim_explanation],
    }

    final: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "stage": "final-evaluation",
        "seed": SEED,
        "detection": detection,
        "simulation": {
            "evidence_tier": 2,
            "note": "Evaluated on held-out simulated runs; see reports/simulation_metrics.json.",
            "available": bool(sim_metrics),
        },
        "drift": {
            "ai4i_train_vs_test": drift_features,
            "simulated_scores": sim_drift,
            "max_psi": round(max(item["psi"] for item in drift_features.values()), 4),
        },
        "retrain_gate_replay": gate,
        "engineering": {
            "latency": _latency(model, X),
            "sample_rows": int(len(X)),
            "mlflow_experiment": MLFLOW_EXPERIMENT,
        },
        "agents": agent,
        "claims": {
            "tier1_test_evaluated": True,
            "tier2_results_are_simulated": True,
            "field_validation_performed": False,
        },
    }
    FINAL_METRICS_PATH.write_text(json.dumps(final, indent=2), encoding="utf-8")

    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name="final-test-evaluation") as run:
            final["mlflow_run_id"] = run.info.run_id
            FINAL_METRICS_PATH.write_text(json.dumps(final, indent=2), encoding="utf-8")
            mlflow.set_tags({"stage": "final", "evidence_tier": "1+2"})
            mlflow.log_params({"threshold": threshold, "seed": SEED, "test_rows": len(test)})
            mlflow.log_metrics(
                {
                    key: detection[key]
                    for key in (
                        "pr_auc",
                        "roc_auc",
                        "precision",
                        "recall",
                        "f1",
                        "brier",
                        "log_loss",
                        "recall_at_precision_0.60",
                    )
                }
            )
            mlflow.log_artifact(str(FINAL_METRICS_PATH))
    except Exception as exc:  # pragma: no cover
        print(f"MLflow final logging skipped: {exc}")

    return final


def main() -> int:
    print("=" * 72)
    print("MotorWatch — final evaluation (frozen AI4I test split)")
    print("=" * 72)
    final = evaluate()
    detection = final["detection"]
    print(
        f"  PR-AUC {detection['pr_auc']:.4f} · ROC-AUC {detection['roc_auc']:.4f} · "
        f"precision {detection['precision']:.4f} · recall {detection['recall']:.4f}"
    )
    print(
        f"  F1 {detection['f1']:.4f} · Brier {detection['brier']:.4f} · "
        f"recall@P60 {detection['recall_at_precision_0.60']:.4f}"
    )
    print(f"  confusion: {detection['confusion_matrix']}")
    print(f"  latency: {final['engineering']['latency']}")
    print(f"  metrics: {FINAL_METRICS_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
