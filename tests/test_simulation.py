"""Simulator and early-warning tests.

These use tiny campaigns so the suite stays fast; the build uses the full
configuration from ``src.config``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DETECTION_FEATURES, EARLY_WARNING_HORIZON_TICKS
from src.simulation.early_warning import (
    WARNING_FEATURES,
    build_warning_features,
    evaluate_events,
)
from src.simulation.simulator import (
    SENSOR_COLUMNS,
    SimulationConfig,
    _failure_rule,
    simulate,
)

SMALL = SimulationConfig(
    runs={"train": 1, "validation": 1, "test": 1},
    motors=2,
    ticks=320,
    seed=7,
)


def test_simulation_is_deterministic():
    first, first_events, _ = simulate(SMALL)
    second, second_events, _ = simulate(SMALL)
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first_events, second_events)


def test_simulation_schema_and_event_consistency():
    readings, events, summary = simulate(SMALL)

    required = {
        "run_id",
        "split",
        "motor_id",
        "Type",
        "tick",
        "timestamp",
        *SENSOR_COLUMNS,
        "health",
        "failure_mode",
        "failure",
    }
    assert required.issubset(readings.columns)
    assert readings[SENSOR_COLUMNS].notna().all().all()
    assert readings["health"].between(0, 1).all()
    assert readings["Tool wear [min]"].between(0, 253.0001).all()
    assert summary["failures"] == len(events)

    # Every recorded failure must be a failure row in the readings.
    failures = readings[readings["failure"]]
    assert len(failures) == len(events)
    merged = events.merge(
        failures[["run_id", "motor_id", "tick"]],
        left_on=["run_id", "motor_id", "failure_tick"],
        right_on=["run_id", "motor_id", "tick"],
        how="left",
        indicator=True,
    )
    assert (merged["_merge"] == "both").all()
    assert (events["lead_ticks"] > 0).all()


def test_failure_rule_uses_documented_conditions():
    # Tool wear rule.
    assert _failure_rule("TWF", "M", 205.0, 40.0, 1500.0, 10.0, 6000.0)
    assert not _failure_rule("TWF", "M", 180.0, 40.0, 1500.0, 10.0, 6000.0)
    # Heat dissipation rule needs both conditions.
    assert _failure_rule("HDF", "M", 40.0, 40.0, 1300.0, 8.0, 6000.0)
    assert not _failure_rule("HDF", "M", 40.0, 40.0, 1500.0, 8.0, 6000.0)
    # Power rule (high and low).
    assert _failure_rule("PWF", "M", 40.0, 40.0, 2500.0, 10.0, 9500.0)
    assert _failure_rule("PWF", "M", 40.0, 20.0, 1200.0, 10.0, 2500.0)
    # Overstrain threshold depends on machine type.
    assert _failure_rule("OSF", "L", 210.0, 55.0, 1400.0, 10.0, 8000.0)
    assert not _failure_rule("OSF", "H", 100.0, 55.0, 1400.0, 10.0, 8000.0)


def test_warning_labels_cover_the_horizon():
    ticks = 80
    failure_tick = 50
    frame = pd.DataFrame(
        {
            "run_id": "r1",
            "motor_id": "M-01",
            "split": "test",
            "Type": "M",
            "tick": np.arange(ticks),
            "Air temperature [K]": np.full(ticks, 300.0),
            "Process temperature [K]": np.full(ticks, 310.0),
            "Rotational speed [rpm]": np.full(ticks, 1500.0),
            "Torque [Nm]": np.full(ticks, 40.0),
            "Tool wear [min]": np.linspace(0, 100, ticks),
            "health": np.where(np.arange(ticks) <= failure_tick, 0.5, 1.0),
            "failure_mode": "",
            "failure": np.arange(ticks) == failure_tick,
        }
    )
    dataset = build_warning_features(frame)
    labels = dataset.set_index("tick")["y"]

    assert labels.loc[failure_tick] == 1
    assert labels.loc[failure_tick - EARLY_WARNING_HORIZON_TICKS] == 1
    assert labels.loc[failure_tick - EARLY_WARNING_HORIZON_TICKS - 1] == 0
    assert labels.loc[EARLY_WARNING_HORIZON_TICKS] == 0
    assert set(WARNING_FEATURES).issubset(dataset.columns)
    assert dataset[WARNING_FEATURES].notna().all().all()
    assert set(DETECTION_FEATURES).issubset(dataset.columns)


def test_event_evaluation_measures_lead_and_false_alerts():
    events = pd.DataFrame(
        [
            {
                "run_id": "r1",
                "split": "test",
                "motor_id": "M-01",
                "mode": "TWF",
                "onset_tick": 10,
                "failure_tick": 100,
                "lead_ticks": 90,
                "lead_minutes": 450,
            }
        ]
    )
    predictions = pd.DataFrame(
        {
            "run_id": ["r1"] * 120,
            "motor_id": ["M-01"] * 120,
            "tick": np.arange(120),
            "prob": np.zeros(120),
        }
    )
    # A false alert long before the failure, and a useful one inside the hour.
    predictions.loc[10, "prob"] = 1.0
    predictions.loc[95, "prob"] = 1.0

    result = evaluate_events(events, predictions, threshold=0.5)
    assert result["events"] == 1
    assert result["detected"] == 1
    assert result["lead_median_minutes"] == 25.0
    assert result["false_alert_episodes"] == 1
    assert result["alert_episodes"] == 2
