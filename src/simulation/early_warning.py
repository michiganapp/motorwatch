"""Early-warning model and lead-time evaluation on simulated campaigns.

The Tier 1 detector answers "is this reading a failure?".  This module answers
the Week 3 question: "will this motor fail within the next hour?", using
trailing-window features over the simulated sensor stream.

Protocol
--------
* Features: current AI4I features + rolling mean/std and 12-tick deltas of the
  five sensors, per ``(run_id, motor_id)``.  The first 12 ticks are warm-up and
  are dropped.
* Label: a failure occurs within the next ``EARLY_WARNING_HORIZON_TICKS``
  (12 ticks = 60 simulated minutes).
* Split: simulated runs, never random rows — rows from one campaign would leak
  through overlapping windows.
* Threshold: selected on validation for recall >= ``TARGET_RECALL`` with the
  best precision.
* Baseline: the Week 2 calibrated detector applied to instantaneous readings.

All numbers from this module are Tier 2 (documented simulation).
"""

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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    CALIBRATED_MODEL_PATH,
    DETECTION_FEATURES,
    EARLY_WARNING_HORIZON_TICKS,
    FIGURES_DIR,
    METRICS_PATH,
    ROOT,
    SEED,
    SIM_METRICS_PATH,
    SIM_STEP_MINUTES,
    TARGET_RECALL,
    WARNING_CARD_PATH,
    WARNING_MODEL_PATH,
)
from src.features.engineering import add_engineered_features
from src.models.calibration import select_threshold

WARNING_COLOR = "#e05a6f"
DETECTOR_COLOR = "#3b82f6"
HEALTH_COLOR = "#0ea5e9"

SENSOR_SHORT = {
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "proc_temp",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
}
ROLLING_SUFFIXES = ("mean_6", "mean_12", "std_12", "delta_12")

WARNING_FEATURES: list[str] = DETECTION_FEATURES + [
    f"{short}_{suffix}" for short in SENSOR_SHORT.values() for suffix in ROLLING_SUFFIXES
]

MIN_LEAD_MINUTES = 30
GROUP_KEYS = ["run_id", "motor_id"]


def _horizon_labels(
    group: pd.DataFrame,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Ticks until the next failure and the within-horizon label."""
    ticks = group["tick"].to_numpy()
    failure_ticks = group.loc[group["failure"], "tick"].to_numpy()
    if len(failure_ticks) == 0:
        unreachable = np.iinfo(np.int64).max
        distance = np.full(len(ticks), unreachable, dtype=np.int64)
        return distance, np.zeros(len(ticks), dtype=int)

    position = np.searchsorted(failure_ticks, ticks, side="left")
    clipped = np.clip(position, 0, len(failure_ticks) - 1)
    next_failure = np.where(
        position < len(failure_ticks),
        failure_ticks[clipped],
        np.iinfo(np.int64).max,
    )
    distance = next_failure - ticks
    label = (distance <= horizon).astype(int)
    return distance, label


def build_warning_features(
    readings: pd.DataFrame,
    horizon: int = EARLY_WARNING_HORIZON_TICKS,
) -> pd.DataFrame:
    """Return one row per reading with trailing-window features and labels."""
    parts: list[pd.DataFrame] = []
    for (run_id, motor_id), group in readings.groupby(GROUP_KEYS, sort=False):
        frame = group.sort_values("tick").reset_index(drop=True)
        enriched = add_engineered_features(frame)

        rolling = pd.DataFrame(index=frame.index)
        for sensor, short in SENSOR_SHORT.items():
            series = frame[sensor]
            rolling[f"{short}_mean_6"] = series.rolling(6, min_periods=6).mean()
            rolling[f"{short}_mean_12"] = series.rolling(12, min_periods=12).mean()
            rolling[f"{short}_std_12"] = series.rolling(12, min_periods=12).std(ddof=0)
            rolling[f"{short}_delta_12"] = series - series.shift(12)

        distance, label = _horizon_labels(frame, horizon)
        block = pd.DataFrame(
            {
                "run_id": run_id,
                "motor_id": motor_id,
                "tick": frame["tick"].to_numpy(),
                "split": frame["split"].to_numpy(),
                "health": frame["health"].to_numpy(),
                "failure": frame["failure"].to_numpy(),
                "ticks_to_failure": distance,
                "y": label,
            }
        )
        block = pd.concat([block, enriched[DETECTION_FEATURES], rolling], axis=1)
        parts.append(block)

    dataset = pd.concat(parts, ignore_index=True)
    # Drop warm-up rows so no rolling feature is incomplete.
    dataset = dataset.dropna(subset=WARNING_FEATURES).reset_index(drop=True)
    return dataset


def build_warning_model(seed: int = SEED) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=seed,
    )


def _binary_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "pr_auc": round(float(average_precision_score(y_true, prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
        "precision": round(float(precision_score(y_true, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predicted, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "positive_rows": int(y_true.sum()),
        "rows": int(len(y_true)),
    }


def _window_start(event: Any, horizon_ticks: int) -> int:
    """First tick that counts as an actionable warning for this event."""
    return max(int(event.onset_tick), int(event.failure_tick) - horizon_ticks)


def _event_leads(
    events: pd.DataFrame,
    predictions: pd.DataFrame,
    threshold: float,
    horizon_ticks: int = EARLY_WARNING_HORIZON_TICKS,
    step_minutes: int = SIM_STEP_MINUTES,
) -> tuple[list[int], int]:
    """Lead times for detected events and the number of missed events.

    A detection must fall inside the model's promise: the last ``horizon_ticks``
    before the failure.  Earlier alerts are not actionable at this horizon and
    are therefore not counted as detections.
    """
    grouped = {
        key: group for key, group in predictions.groupby(GROUP_KEYS, sort=False)
    }
    leads: list[int] = []
    missed = 0
    for event in events.itertuples():
        group = grouped.get((event.run_id, event.motor_id))
        if group is None:
            missed += 1
            continue
        start = _window_start(event, horizon_ticks)
        window = group[
            (group["tick"] >= start) & (group["tick"] <= event.failure_tick)
        ]
        alerts = window[window["prob"] >= threshold]
        if alerts.empty:
            missed += 1
            continue
        first_alert = int(alerts["tick"].min())
        leads.append(int((event.failure_tick - first_alert) * step_minutes))
    return leads, missed


def evaluate_events(
    events: pd.DataFrame,
    predictions: pd.DataFrame,
    threshold: float,
    horizon_ticks: int = EARLY_WARNING_HORIZON_TICKS,
    step_minutes: int = SIM_STEP_MINUTES,
) -> dict[str, Any]:
    """Lead time and false-alert rate for one scoring method.

    ``predictions`` must have ``run_id``, ``motor_id``, ``tick`` and ``prob``.
    An event is detected if an alert is raised inside the final ``horizon_ticks``
    before it.  Alerts outside every such window are false alerts.
    """
    leads, missed = _event_leads(events, predictions, threshold, horizon_ticks, step_minutes)

    # False alerts: contiguous alert episodes that do not overlap any window.
    alert_episodes = 0
    false_episodes = 0
    for (run_id, motor_id), group in predictions.groupby(GROUP_KEYS, sort=False):
        ordered = group.sort_values("tick")
        flags = (ordered["prob"] >= threshold).to_numpy()
        if not flags.any():
            continue
        motor_events = events[
            (events["run_id"] == run_id) & (events["motor_id"] == motor_id)
        ]
        useful = np.zeros(len(ordered), dtype=bool)
        ticks = ordered["tick"].to_numpy()
        for event in motor_events.itertuples():
            start = _window_start(event, horizon_ticks)
            useful |= (ticks >= start) & (ticks <= event.failure_tick)

        starts = np.flatnonzero(flags & ~np.r_[False, flags[:-1]])
        ends = np.flatnonzero(flags & ~np.r_[flags[1:], False])
        for start, end in zip(starts, ends, strict=True):
            alert_episodes += 1
            if not useful[start : end + 1].any():
                false_episodes += 1

    motor_hours = float(
        predictions.groupby(GROUP_KEYS).size().sum() * step_minutes / 60.0
    )
    lead_array = np.asarray(leads, dtype=float)
    return {
        "events": int(len(events)),
        "detected": int(len(leads)),
        "missed": int(missed),
        "detection_rate": round(len(leads) / len(events), 4) if len(events) else 0.0,
        "lead_median_minutes": round(float(np.median(lead_array)), 1) if len(leads) else 0.0,
        "lead_mean_minutes": round(float(lead_array.mean()), 1) if len(leads) else 0.0,
        "lead_p10_minutes": (
            round(float(np.percentile(lead_array, 10)), 1) if len(leads) else 0.0
        ),
        "share_lead_ge_30min": (
            round(float((lead_array >= MIN_LEAD_MINUTES).mean()), 4) if len(leads) else 0.0
        ),
        "alert_episodes": int(alert_episodes),
        "false_alert_episodes": int(false_episodes),
        "false_alerts_per_motor_hour": (
            round(false_episodes / motor_hours, 4) if motor_hours else 0.0
        ),
        "motor_hours": round(motor_hours, 1),
    }


def score_detector(readings: pd.DataFrame) -> pd.DataFrame:
    """Score instantaneous readings with the Week 2 calibrated detector."""
    model = joblib.load(CALIBRATED_MODEL_PATH)
    enriched = add_engineered_features(readings)
    prob = model.predict_proba(enriched[DETECTION_FEATURES])[:, 1]
    threshold = 0.5
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        threshold = metrics.get("operating_point", {}).get("decision_threshold", 0.5)

    return pd.DataFrame(
        {
            "run_id": readings["run_id"].to_numpy(),
            "motor_id": readings["motor_id"].to_numpy(),
            "tick": readings["tick"].to_numpy(),
            "prob": prob,
            "threshold": threshold,
        }
    )


def _pick_example_event(
    test_events: pd.DataFrame,
    predictions: pd.DataFrame,
    threshold: float,
) -> pd.Series | None:
    """Detected event with the longest lead, for the timeline figure."""
    candidates: list[tuple[int, pd.Series]] = []
    for event in test_events.itertuples():
        group = predictions[
            (predictions["run_id"] == event.run_id)
            & (predictions["motor_id"] == event.motor_id)
        ]
        start = _window_start(event, EARLY_WARNING_HORIZON_TICKS)
        window = group[
            (group["tick"] >= start) & (group["tick"] <= event.failure_tick)
        ]
        alerts = window[window["prob"] >= threshold]
        if alerts.empty:
            continue
        lead = event.failure_tick - int(alerts["tick"].min())
        candidates.append((lead, pd.Series(event._asdict())))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _save_figures(
    dataset: pd.DataFrame,
    predictions: pd.DataFrame,
    detector: pd.DataFrame,
    detector_threshold: float,
    events: pd.DataFrame,
    threshold: float,
) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []

    test_events = events[events["split"] == "test"]
    if test_events.empty:
        return figures

    example = _pick_example_event(test_events, predictions, threshold)
    if example is not None:
        trace = dataset[
            (dataset["run_id"] == example["run_id"])
            & (dataset["motor_id"] == example["motor_id"])
        ].sort_values("tick")
        trace_pred = predictions[
            (predictions["run_id"] == example["run_id"])
            & (predictions["motor_id"] == example["motor_id"])
        ].sort_values("tick")

        # Zoom on the failure: 20 simulated hours before, 5 after.
        fail_tick = int(example["failure_tick"])
        start_tick = max(0, fail_tick - 240)
        end_tick = fail_tick + 60
        trace = trace[(trace["tick"] >= start_tick) & (trace["tick"] <= end_tick)]
        trace_pred = trace_pred[
            (trace_pred["tick"] >= start_tick) & (trace_pred["tick"] <= end_tick)
        ]
        hours = trace["tick"].to_numpy() * SIM_STEP_MINUTES / 60.0
        fail_hour = fail_tick * SIM_STEP_MINUTES / 60.0
        horizon_start = (fail_tick - EARLY_WARNING_HORIZON_TICKS) * SIM_STEP_MINUTES / 60.0

        fig, axes = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True)
        axes[0].plot(hours, trace["health"], color=HEALTH_COLOR, label="health (1 = new)")
        axes[0].axvline(
            example["onset_tick"] * SIM_STEP_MINUTES / 60.0,
            color="#94a3b8",
            linestyle=":",
            label="degradation onset",
        )
        axes[0].axvline(fail_hour, color=WARNING_COLOR, linestyle="--", label="failure")
        axes[0].axvspan(horizon_start, fail_hour, color=WARNING_COLOR, alpha=0.08)
        axes[0].set_ylabel("Health")
        axes[0].set_ylim(0, 1.05)
        axes[0].legend(fontsize=8, loc="lower left")
        axes[0].grid(alpha=0.3)
        axes[0].set_title(
            f"Early warning on {example['run_id']} · {example['motor_id']} · "
            f"{example['mode']} (last 20 h)"
        )

        axes[1].plot(
            trace_pred["tick"].to_numpy() * SIM_STEP_MINUTES / 60.0,
            trace_pred["prob"],
            color=WARNING_COLOR,
            label="failure within 1 h (score)",
        )
        axes[1].axhline(
            threshold,
            color="#f0a020",
            linestyle="--",
            label=f"alert threshold {threshold:.2f}",
        )
        axes[1].axvspan(horizon_start, fail_hour, color=WARNING_COLOR, alpha=0.08)
        axes[1].set_ylabel("Score")
        axes[1].set_xlabel("Simulated hours since run start")
        axes[1].legend(fontsize=8, loc="upper left")
        axes[1].grid(alpha=0.3)
        path = FIGURES_DIR / "14_simulation_health_trace.png"
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        figures.append(str(path.relative_to(ROOT)))

    # Lead-time comparison: early warning vs the instantaneous detector.
    warning_leads, _ = _event_leads(test_events, predictions, threshold)
    detector_leads, _ = _event_leads(test_events, detector, detector_threshold)
    # Leads are capped by the one-hour horizon; shift by an epsilon so an exact
    # 60-minute lead lands in the final 45-60 bin rather than a phantom bin.
    bins = np.arange(0, EARLY_WARNING_HORIZON_TICKS * SIM_STEP_MINUTES + 1, 15)
    edge = 0.01
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(
        [
            [value - edge for value in detector_leads],
            [value - edge for value in warning_leads],
        ],
        bins=bins,
        color=[DETECTOR_COLOR, WARNING_COLOR],
        label=[
            (
                f"Instantaneous detector (median {np.median(detector_leads):.0f} min)"
                if detector_leads
                else "Instantaneous detector (no alerts)"
            ),
            (
                f"Early-warning model (median {np.median(warning_leads):.0f} min)"
                if warning_leads
                else "Early-warning model (no alerts)"
            ),
        ],
    )
    ax.set_xlabel("Lead time before failure (simulated minutes)")
    ax.set_ylabel("Failure episodes")
    ax.set_title("Lead time inside the one-hour warning window")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    path = FIGURES_DIR / "15_lead_time_comparison.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(str(path.relative_to(ROOT)))

    # Precision-recall curve on the simulated test runs.
    test_rows = dataset[dataset["split"] == "test"]
    scored = predictions.merge(
        test_rows[["run_id", "motor_id", "tick", "y"]],
        on=["run_id", "motor_id", "tick"],
        how="inner",
    )
    if not scored.empty:
        precision, recall, _ = precision_recall_curve(scored["y"], scored["prob"])
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(recall, precision, color=WARNING_COLOR)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Failure within 1 hour — simulated test runs")
        ax.grid(alpha=0.3)
        path = FIGURES_DIR / "16_warning_pr_curve.png"
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        figures.append(str(path.relative_to(ROOT)))

    return figures


def run_early_warning(
    readings: pd.DataFrame,
    events: pd.DataFrame,
    simulation_summary: dict[str, Any],
) -> dict[str, Any]:
    """Train, threshold, evaluate and persist the early-warning model."""
    print("Building trailing-window features for the warning model...")
    dataset = build_warning_features(readings)
    print(
        f"  {len(dataset):,} rows · "
        f"{int(dataset['y'].sum()):,} positive labels "
        f"({dataset['y'].mean():.2%})"
    )

    train = dataset[dataset["split"] == "train"]
    validation = dataset[dataset["split"] == "validation"]
    test = dataset[dataset["split"] == "test"]

    model = build_warning_model()
    print(f"  fitting on {len(train):,} training rows...")
    model.fit(train[WARNING_FEATURES], train["y"])

    val_prob = model.predict_proba(validation[WARNING_FEATURES])[:, 1]
    operating = select_threshold(
        validation["y"].to_numpy(),
        val_prob,
        target_recall=TARGET_RECALL,
    )
    threshold = float(operating["threshold"])
    print(
        f"  validation threshold {threshold:.4f} · "
        f"precision {operating['precision']:.3f} · recall {operating['recall']:.3f}"
    )

    test_prob = model.predict_proba(test[WARNING_FEATURES])[:, 1]
    test_metrics = _binary_metrics(test["y"].to_numpy(), test_prob, threshold)

    predictions = pd.DataFrame(
        {
            "run_id": test["run_id"].to_numpy(),
            "motor_id": test["motor_id"].to_numpy(),
            "tick": test["tick"].to_numpy(),
            "prob": test_prob,
        }
    )
    test_events = events[events["split"] == "test"]
    warning_events = evaluate_events(test_events, predictions, threshold)

    detector = score_detector(readings[readings["split"] == "test"])
    detector_threshold = float(detector["threshold"].iloc[0])
    detector_events = evaluate_events(test_events, detector, detector_threshold)
    detector_rows = dataset[dataset["split"] == "test"].merge(
        detector[["run_id", "motor_id", "tick", "prob"]].rename(
            columns={"prob": "prob_detector"}
        ),
        on=["run_id", "motor_id", "tick"],
        how="inner",
    )
    detector_test_metrics = _binary_metrics(
        detector_rows["y"].to_numpy(),
        detector_rows["prob_detector"].to_numpy(),
        detector_threshold,
    )

    print(
        f"  test PR-AUC {test_metrics['pr_auc']:.3f} · "
        f"recall {test_metrics['recall']:.3f} · "
        f"events {warning_events['detected']}/{warning_events['events']} · "
        f"median lead {warning_events['lead_median_minutes']:.0f} min"
    )
    print(
        f"  detector baseline: events {detector_events['detected']}/{detector_events['events']} · "
        f"median lead {detector_events['lead_median_minutes']:.0f} min"
    )

    joblib.dump(model, WARNING_MODEL_PATH)
    figures = _save_figures(
        dataset,
        predictions,
        detector,
        detector_threshold,
        events,
        threshold,
    )

    metrics: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "stage": "week3-early-warning",
        "simulator": simulation_summary,
        "warning_model": {
            "model": "HistGradientBoosting (class-balanced)",
            "features": len(WARNING_FEATURES),
            "feature_names": WARNING_FEATURES,
            "horizon_ticks": EARLY_WARNING_HORIZON_TICKS,
            "horizon_minutes": EARLY_WARNING_HORIZON_TICKS * SIM_STEP_MINUTES,
            "threshold": round(threshold, 6),
            "threshold_method": operating["method"],
            "validation": {
                "precision": operating["precision"],
                "recall": operating["recall"],
                "target_recall": operating["target_recall"],
                "pr_auc": round(float(average_precision_score(validation["y"], val_prob)), 4),
            },
            "test": test_metrics,
            "events": warning_events,
        },
        "baseline_detector": {
            "model": "Week 2 calibrated detector (instantaneous)",
            "threshold": detector_threshold,
            "test": detector_test_metrics,
            "events": detector_events,
        },
        "figures": figures,
        "ai4i_test_set_touched": False,
        "notes": [
            "All numbers are Tier 2: generated by the documented simulator, not measured in a plant.",
            "Runs, not rows, are split to avoid leakage through overlapping windows.",
            "The label horizon is 12 ticks (60 simulated minutes).",
            "A detection must fall inside the final hour before failure; earlier alerts count as false.",
            "Lead time is the gap between the first in-window alert and the failure tick, so it is capped by the horizon.",
            "The instantaneous detector is applied zero-shot; it was trained on AI4I, not on this simulator.",
            "These scores are not calibrated probabilities; the threshold is chosen for recall.",
        ],
    }
    SIM_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    warning_card = {
        "name": "MotorWatch early-warning model",
        "version": "0.1.0-simulated",
        "stage": "week3-early-warning",
        "trained_at": metrics["generated_at"],
        "simulator": {
            "motors": simulation_summary["motor_count"],
            "ticks_per_run": simulation_summary["ticks_per_run"],
            "step_minutes": simulation_summary["step_minutes"],
            "seed": simulation_summary["seed"],
            "runs": {
                split: info["runs"] for split, info in simulation_summary["runs"].items()
            },
            "failure_modes": simulation_summary["failures_by_mode"],
            "lead_minutes": simulation_summary["lead_minutes"],
        },
        "target": "Failure within the next 12 ticks (60 simulated minutes)",
        "features": WARNING_FEATURES,
        "threshold": round(threshold, 6),
        "metrics": {
            "validation": metrics["warning_model"]["validation"],
            "test": test_metrics,
            "events": warning_events,
        },
        "baseline": {
            "model": "Week 2 calibrated detector (instantaneous)",
            "threshold": detector_threshold,
            "events": detector_events,
        },
        "evidence_tier": 2,
        "limitations": [
            "Trained and evaluated entirely on a synthetic simulator.",
            "Failure timing is generator-defined; real lead times will differ.",
            "Lead time is measured inside a one-hour window and is capped by it.",
            "The simulator encodes the AI4I rules, so the task is easier than field data.",
            "The baseline detector is applied zero-shot to simulated data.",
            "Scores are ranking scores, not calibrated failure probabilities.",
        ],
    }
    WARNING_CARD_PATH.write_text(json.dumps(warning_card, indent=2), encoding="utf-8")
    print(f"  card: {WARNING_CARD_PATH.relative_to(ROOT)}")
    print(f"  metrics: {SIM_METRICS_PATH.relative_to(ROOT)}")
    return metrics
