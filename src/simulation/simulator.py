"""Documented ten-motor replay simulator (Tier 2 evidence).

AI4I 2020 has no timestamps, so it cannot support an early-warning claim.  This
module generates a ten-motor line whose sensor streams stay inside the AI4I
operating envelope and whose degradation follows the dataset's documented
failure rules (tool wear, heat dissipation, power and overstrain).

Every failure is preceded by a known degradation onset, which is what makes
lead-time measurement possible.  The simulator is a scenario generator, not a
digital twin: results derived from it are labelled Tier 2 in the claims
register and must never be presented as field evidence.

Deterministic by construction: a run is a function of ``(seed, split, index)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    MACHINE_TYPES,
    SEED,
    SIM_MOTORS,
    SIM_RUNS,
    SIM_STEP_MINUTES,
    SIM_TICKS,
)

START_TIMESTAMP = pd.Timestamp("2026-01-05T00:00:00Z")

# Degradation profiles at full severity (d = 1).  Deltas are applied on top of
# the motor's healthy baseline and scaled by the degradation curve.
MODE_PROFILES: dict[str, dict[str, float]] = {
    # Tool wear failure: wear accelerates, torque rises, speed drops.
    "TWF": {"rpm": -140.0, "torque": 14.0, "temp": 0.0, "wear_extra": 4.6},
    # Heat dissipation failure: temperature difference collapses, speed falls.
    "HDF": {"rpm": -260.0, "torque": 0.0, "temp": -4.8, "wear_extra": 0.6},
    # Power failure: power pushed above the documented 9,000 W limit.
    "PWF": {"rpm": 220.0, "torque": 36.0, "temp": 0.8, "wear_extra": 0.4},
    # Overstrain failure: torque rises while the tool is already worn.
    "OSF": {"rpm": -40.0, "torque": 30.0, "temp": 0.4, "wear_extra": 3.0},
}

MOTOR_IDS = [f"M-{index:02d}" for index in range(1, SIM_MOTORS + 1)]

SENSOR_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Documented AI4I failure rules.  A simulated failure happens when the sensor
# stream first crosses the rule for its mode, which is exactly how the dataset's
# labels were generated.
OSF_LIMIT_BY_TYPE = {"L": 11_000.0, "M": 12_000.0, "H": 13_000.0}


def _failure_rule(
    mode: str,
    motor_type: str,
    wear: float,
    torque: float,
    rpm: float,
    temp_diff: float,
    power: float,
) -> bool:
    if mode == "TWF":
        return wear >= 200.0
    if mode == "HDF":
        return temp_diff < 8.6 and rpm < 1_380.0
    if mode == "PWF":
        return power < 3_500.0 or power > 9_000.0
    if mode == "OSF":
        return wear * torque > OSF_LIMIT_BY_TYPE.get(motor_type, 12_000.0)
    return False


@dataclass(frozen=True)
class SimulationConfig:
    """Knobs for one simulation build; defaults come from ``src.config``."""

    runs: dict[str, int] = field(default_factory=lambda: dict(SIM_RUNS))
    motors: int = SIM_MOTORS
    ticks: int = SIM_TICKS
    seed: int = SEED
    lead_range: tuple[int, int] = (72, 288)  # 6 to 24 simulated hours
    spike_probability: float = 0.004


def _episode_schedule(
    rng: np.random.Generator,
    ticks: int,
    lead_range: tuple[int, int],
) -> list[tuple[int, int, str]]:
    """Return ``(onset, failure, mode)`` episodes with spacing between them."""
    schedule: list[tuple[int, int, str]] = []
    cursor = int(rng.integers(70, 180))
    while True:
        lead = int(rng.integers(lead_range[0], lead_range[1] + 1))
        failure = cursor + lead
        if failure > ticks - 20:
            break
        mode = str(rng.choice(list(MODE_PROFILES)))
        schedule.append((cursor, failure, mode))
        cursor = failure + int(rng.integers(170, 400))
    return schedule


def _simulate_motor(
    rng: np.random.Generator,
    run_id: str,
    motor_id: str,
    motor_type: str,
    config: SimulationConfig,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    ticks = config.ticks
    schedule = _episode_schedule(rng, ticks, config.lead_range)

    base_air = float(rng.normal(300.0, 1.4))
    base_offset = float(rng.normal(10.0, 0.7))
    base_rpm = float(rng.normal(1540.0, 130.0))
    base_torque = float(rng.normal(40.0, 7.0))
    # Keep the healthy operating point well inside the PWF power band so a PWF
    # episode cannot "fail" from noise on its first tick.
    speed_factor = 2.0 * math.pi * base_rpm / 60.0
    base_power = base_torque * speed_factor
    if base_power > 7_600.0:
        base_torque = 7_600.0 / speed_factor
    elif base_power < 4_400.0:
        base_torque = 4_400.0 / speed_factor
    wear = float(rng.uniform(0.0, 25.0))

    air_values = np.empty(ticks)
    process_values = np.empty(ticks)
    rpm_values = np.empty(ticks)
    torque_values = np.empty(ticks)
    wear_values = np.empty(ticks)
    health_values = np.empty(ticks)
    mode_values: list[str] = [""] * ticks
    failure_values = np.zeros(ticks, dtype=bool)

    # Nuisance spikes: short, sensor-only excursions that must not be failures.
    spike_left = 0
    spike_torque = 0.0
    spike_rpm = 0.0
    spike_temp = 0.0

    episode_index = 0
    active_mode: str | None = None
    onset = 0
    failure_tick = 0
    events: list[dict[str, Any]] = []

    for tick in range(ticks):
        if active_mode is None and episode_index < len(schedule) and tick == schedule[episode_index][0]:
            onset, failure_tick, active_mode = schedule[episode_index]
            # A worn tool is normally replaced before a wear-degradation episode.
            if active_mode == "TWF" and wear > 170.0:
                wear = float(rng.uniform(20.0, 90.0))

        severity = 0.0
        if active_mode is not None:
            span = max(failure_tick - onset, 1)
            severity = min(((tick - onset) / span) ** 1.6, 3.0)

        profile = MODE_PROFILES[active_mode] if active_mode else None

        spike_active = spike_left > 0
        if spike_active:
            spike_left -= 1
        elif rng.random() < config.spike_probability:
            spike_left = int(rng.integers(1, 4))
            spike_torque = float(rng.normal(9.0, 2.0))
            spike_rpm = float(rng.normal(-90.0, 20.0))
            spike_temp = float(rng.normal(1.2, 0.3))
            spike_active = True

        spike_torque_now = spike_torque if spike_active else 0.0
        spike_rpm_now = spike_rpm if spike_active else 0.0
        spike_temp_now = spike_temp if spike_active else 0.0

        air = base_air + float(rng.normal(0.0, 0.35))
        temperature_delta = 0.0 if profile is None else profile["temp"] * severity
        process = (
            air
            + base_offset
            + temperature_delta
            + spike_temp_now
            + float(rng.normal(0.0, 0.25))
        )

        rpm_delta = 0.0 if profile is None else profile["rpm"] * severity**1.2
        rpm = base_rpm + rpm_delta + float(rng.normal(0.0, 18.0)) + spike_rpm_now

        torque_delta = 0.0 if profile is None else profile["torque"] * severity**1.2
        torque = base_torque + torque_delta + float(rng.normal(0.0, 1.4)) + spike_torque_now

        if active_mode is None:
            wear += 0.06
            # Routine tool change keeps healthy wear inside the AI4I envelope.
            if wear > 215.0:
                wear = float(rng.uniform(0.0, 15.0))
        else:
            wear += 0.06 + profile["wear_extra"] * severity

        air = max(air, 292.0)
        process = max(process, air + 6.0)
        rpm = max(rpm, 950.0)
        torque = max(torque, 3.0)
        wear = min(max(wear, 0.0), 253.0)

        failed = False
        if active_mode is not None:
            # A transient spike must not be labelled a failure; the rule is
            # evaluated on untampered ticks, and failure waits for the next one.
            crossed = False
            if not spike_active:
                power = torque * 2.0 * math.pi * rpm / 60.0
                crossed = _failure_rule(
                    active_mode,
                    motor_type,
                    wear,
                    torque,
                    rpm,
                    process - air,
                    power,
                )
            # Hard stop: a run ends rather than degrade forever.
            failed = crossed or tick >= ticks - 1

        air_values[tick] = air
        process_values[tick] = process
        rpm_values[tick] = rpm
        torque_values[tick] = torque
        wear_values[tick] = wear
        health_values[tick] = max(0.0, 1.0 - severity)
        failure_values[tick] = bool(failed)
        if active_mode is not None:
            mode_values[tick] = active_mode

        if failed:
            failure_tick = tick
            events.append(
                {
                    "run_id": run_id,
                    "motor_id": motor_id,
                    "mode": active_mode,
                    "onset_tick": int(onset),
                    "failure_tick": int(tick),
                    "lead_ticks": int(tick - onset),
                    "lead_minutes": int((tick - onset) * SIM_STEP_MINUTES),
                }
            )
            # Repair: the next tick restarts from a healthy state.
            episode_index += 1
            active_mode = None
            severity = 0.0
            wear = float(rng.uniform(0.0, 30.0))
            # If degradation ran longer than planned, move the next episode.
            if episode_index < len(schedule):
                next_onset, next_failure, next_mode = schedule[episode_index]
                if next_onset <= tick:
                    gap = int(rng.integers(120, 260))
                    schedule[episode_index] = (
                        tick + gap,
                        tick + gap + (next_failure - next_onset),
                        next_mode,
                    )

    timestamps = START_TIMESTAMP + pd.to_timedelta(np.arange(ticks) * SIM_STEP_MINUTES, unit="m")
    frame = pd.DataFrame(
        {
            "run_id": run_id,
            "motor_id": motor_id,
            "Type": motor_type,
            "tick": np.arange(ticks),
            "timestamp": timestamps,
            "Air temperature [K]": air_values,
            "Process temperature [K]": process_values,
            "Rotational speed [rpm]": rpm_values,
            "Torque [Nm]": torque_values,
            "Tool wear [min]": wear_values,
            "health": health_values,
            "failure_mode": mode_values,
            "failure": failure_values,
        }
    )
    return frame, events


def simulate(
    config: SimulationConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return ``(readings, events, summary)`` for every configured run.

    Runs are grouped into ``train`` / ``validation`` / ``test`` simulated
    campaigns.  The AI4I test split is a different artifact and is untouched.
    """
    config = config or SimulationConfig()
    frames: list[pd.DataFrame] = []
    events: list[dict[str, Any]] = []
    run_summary: dict[str, Any] = {}

    run_counter = 0
    for split, n_runs in config.runs.items():
        run_ids: list[str] = []
        for index in range(n_runs):
            run_id = f"{split}-r{index + 1:02d}"
            run_ids.append(run_id)
            rng = np.random.default_rng(config.seed + run_counter)
            run_counter += 1
            for motor_number in range(config.motors):
                motor_id = f"M-{motor_number + 1:02d}"
                motor_type = MACHINE_TYPES[motor_number % len(MACHINE_TYPES)]
                frame, run_events = _simulate_motor(
                    rng, run_id, motor_id, motor_type, config
                )
                frame["split"] = split
                frames.append(frame)
                for event in run_events:
                    event["split"] = split
                    events.append(event)
        run_summary[split] = {
            "runs": n_runs,
            "run_ids": run_ids,
            "motor_hours": round(
                n_runs * config.motors * config.ticks * SIM_STEP_MINUTES / 60.0, 1
            ),
        }

    readings = pd.concat(frames, ignore_index=True)
    event_frame = pd.DataFrame(events)
    event_frame = event_frame[
        [
            "run_id",
            "split",
            "motor_id",
            "mode",
            "onset_tick",
            "failure_tick",
            "lead_ticks",
            "lead_minutes",
        ]
    ].sort_values(["split", "run_id", "failure_tick"])

    summary: dict[str, Any] = {
        "step_minutes": SIM_STEP_MINUTES,
        "motor_count": config.motors,
        "ticks_per_run": config.ticks,
        "seed": config.seed,
        "runs": run_summary,
        "rows": int(len(readings)),
        "failures": int(len(event_frame)),
        "failures_by_mode": event_frame["mode"].value_counts().to_dict(),
        "lead_minutes": {
            "min": int(event_frame["lead_minutes"].min()),
            "max": int(event_frame["lead_minutes"].max()),
            "median": float(event_frame["lead_minutes"].median()),
        },
        "splits": {
            split: {
                "rows": int((readings["split"] == split).sum()),
                "failures": int((event_frame["split"] == split).sum()),
            }
            for split in config.runs
        },
        "notes": [
            "Synthetic scenario generator, not a digital twin.",
            "Degradation follows the AI4I documented rules; RNF is excluded because it is random by definition.",
            "Sensor streams stay inside the AI4I operating envelope so the Tier 1 detector can score them.",
        ],
    }
    return readings, event_frame, summary
