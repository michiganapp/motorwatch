"""Deterministic mock data for the dashboard prototype.

This module exists so the UI can be built and reviewed before the simulator
(Week 3) and model integration (Week 4) are finished.  Every value is generated
from a fixed formula and is labelled as simulated in the UI.
"""

from __future__ import annotations

import math

import pandas as pd

INITIAL_RISK = [8, 13, 48, 17, 87, 10, 22, 56, 12, 19]
MOTOR_TYPES = ["L", "M", "L", "H", "M", "L", "M", "H", "L", "M"]
SCENARIOS = ["mixed", "normal", "degrade", "drift"]
MAX_TICK = 160


def status_for(risk: float) -> str:
    if risk >= 75:
        return "critical"
    if risk >= 40:
        return "warning"
    return "healthy"


def _drift(scenario: str, index: int) -> float:
    if scenario == "normal":
        return -2.0
    if scenario == "degrade":
        return 2.5 if index % 3 == 0 else 0.7
    if scenario == "drift":
        return 0.4
    # mixed
    if index == 4:
        return 1.1
    if index in (2, 7):
        return 0.6
    return -0.25


def _risk_at(scenario: str, index: int, tick: int, inject_tick: int | None = None) -> float:
    risk = INITIAL_RISK[index] + _drift(scenario, index) * tick
    risk += 2.5 * math.sin(tick / 6.0 + index)
    if inject_tick is not None and index == 2 and tick >= inject_tick:
        risk += 38.0
    return max(2.0, min(99.0, risk))


def motor_at(
    index: int,
    scenario: str,
    tick: int,
    inject_tick: int | None = None,
) -> dict:
    risk = _risk_at(scenario, index, tick, inject_tick)
    temp = 36.0 + risk * 0.43 + 1.8 * math.sin(tick / 3.0 + index)
    rpm = int(1500 - risk * 1.3 + 20 * math.sin(tick / 4.0 + index))
    torque = 18.0 + risk * 0.12 + 1.2 * math.cos(tick / 3.0 + index)
    wear = min(260.0, 40.0 + 0.1 * tick + 11.0 * index)
    return {
        "id": f"M-{index + 1:02d}",
        "index": index,
        "type": MOTOR_TYPES[index],
        "risk": int(round(risk)),
        "risk_raw": risk,
        "temp": temp,
        "rpm": rpm,
        "torque": torque,
        "wear": wear,
        "status": status_for(risk),
    }


def build_motors(
    scenario: str = "mixed",
    tick: int = 0,
    inject_tick: int | None = None,
) -> list[dict]:
    return [motor_at(i, scenario, tick, inject_tick) for i in range(10)]


def history_frame(
    motor_index: int,
    scenario: str,
    tick: int,
    inject_tick: int | None = None,
    window: int = 40,
) -> pd.DataFrame:
    start = max(0, tick - window + 1)
    rows = []
    for t in range(start, tick + 1):
        motor = motor_at(motor_index, scenario, t, inject_tick)
        rows.append(
            {
                "tick": t,
                "time": f"T+{t * 5:04d}m",
                "temperature_c": round(motor["temp"], 2),
                "rpm": motor["rpm"],
                "torque_nm": round(motor["torque"], 2),
                "tool_wear_min": round(motor["wear"], 1),
                "risk": motor["risk"],
                "status": motor["status"],
            }
        )
    return pd.DataFrame(rows)


def threshold_events(history: pd.DataFrame) -> dict[str, int | None]:
    """First tick at which each threshold is crossed (simulation only)."""
    events: dict[str, int | None] = {"warning": None, "critical": None, "failure": None}
    for _, row in history.iterrows():
        if events["warning"] is None and row["risk"] >= 40:
            events["warning"] = int(row["tick"])
        if events["critical"] is None and row["risk"] >= 75:
            events["critical"] = int(row["tick"])
        if events["failure"] is None and row["risk"] >= 95:
            events["failure"] = int(row["tick"])
    return events


def alerts_from_motors(motors: list[dict], tick: int) -> list[list[str]]:
    rows: list[list[str]] = []
    for motor in motors:
        if motor["status"] == "healthy":
            continue
        severity = "critical" if motor["status"] == "critical" else "warning"
        message = (
            "High simulated failure risk — inspect immediately"
            if severity == "critical"
            else "Elevated simulated risk — review sensor trend"
        )
        rows.append(
            [
                str(tick),
                motor["id"],
                f'<span class="mw-pill {severity}">{severity.upper()}</span>',
                message,
                "Open",
            ]
        )
    if any(m["risk"] >= 95 for m in motors):
        rows.insert(
            0,
            [
                str(tick),
                "M-05",
                '<span class="mw-pill critical">CRITICAL</span>',
                "Simulated failure event (demo threshold 95+)",
                "Open",
            ],
        )
    return rows[:12]


def audit_rows() -> list[list[str]]:
    return [
        ["09:41:12", "Reviewer Demo", "viewer", "Signed in"],
        ["09:41:28", "Reviewer Demo", "viewer", "Opened M-05 analytics"],
        ["09:42:03", "Manager Demo", "manager", "Acknowledged critical alert on M-05"],
        ["09:42:41", "Engineer Demo", "engineer", "Exported sensor history CSV"],
        ["09:43:10", "Engineer Demo", "engineer", "Injected simulated fault into M-03"],
        ["09:44:02", "Admin Demo", "admin", "Viewed model card v0.1.0-baseline"],
        ["09:45:19", "Admin Demo", "admin", "Ran gated retraining comparison"],
        ["09:45:55", "System", "system", "Agent explanation generated (template fallback)"],
    ]


def users() -> list[list[str]]:
    return [
        ["Admin Demo", "admin", "Active"],
        ["Manager Demo", "manager", "Active"],
        ["Engineer Demo", "engineer", "Active"],
        ["Reviewer Demo", "viewer", "Active"],
    ]


def agent_output(motor: dict) -> dict:
    severity = motor["status"]
    return {
        "motor_id": motor["id"],
        "score": motor["risk"],
        "status": severity,
        "evidence": [
            ("Torque", f"{motor['torque']:.1f} Nm", "above normal band"),
            ("Power", f"{motor['torque'] * 2 * math.pi * motor['rpm'] / 60:,.0f} W", "elevated"),
            ("Tool wear", f"{motor['wear']:.0f} min", "approaching wear threshold"),
            ("Temperature", f"{motor['temp']:.1f} °C", "within observed range"),
        ],
        "analysis": (
            f"{motor['id']} is in the {severity} band with a simulated risk score of "
            f"{motor['risk']}/100. The strongest measured contributors are torque and "
            "mechanical power, with tool wear trending upward. This is an explanation of "
            "the model's inputs, not a confirmed root cause."
        ),
        "recommendation": (
            "Inspect the tool and drive load, verify lubrication and alignment, and review "
            "the last 40 readings before scheduling any intervention. Escalate to a "
            "maintenance engineer if the critical state persists."
        ),
        "draft": (
            f"[{severity.upper()}] {motor['id']}: simulated failure risk {motor['risk']}/100. "
            "Elevated torque and power with rising tool wear. Please review the sensor trend "
            "and inspect the tool/load path. Model v0.1.0-baseline · simulated demo."
        ),
        "policy": "Notification drafted; delivery requires human approval.",
        "latency_ms": 312,
        "fallback": True,
    }


def drift_rows() -> list[list[str]]:
    return [
        ["Air temperature", "0.04", '<span class="mw-pill healthy">STABLE</span>'],
        ["Rotational speed", "0.12", '<span class="mw-pill warning">MONITOR</span>'],
        ["Torque", "0.31", '<span class="mw-pill critical">DRIFT</span>'],
        ["Tool wear", "0.08", '<span class="mw-pill healthy">STABLE</span>'],
        ["Power", "0.22", '<span class="mw-pill critical">DRIFT</span>'],
    ]


def retrain_rows() -> list[list[str]]:
    return [
        ["PR-AUC", "0.881", "0.903", "+0.022"],
        ["Recall", "0.745", "0.824", "+0.079"],
        ["F1", "0.826", "0.851", "+0.025"],
        ["Brier", "0.010", "0.009", "-0.001"],
    ]


def snapshot_csv(motors: list[dict], tick: int) -> str:
    lines = ["tick,motor,type,risk,status,temperature_c,rpm,torque_nm,tool_wear_min"]
    for motor in motors:
        lines.append(
            f"{tick},{motor['id']},{motor['type']},{motor['risk']},{motor['status']},"
            f"{motor['temp']:.2f},{motor['rpm']},{motor['torque']:.2f},{motor['wear']:.1f}"
        )
    return "\n".join(lines)
