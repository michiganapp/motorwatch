"""Deterministic alert state machine.

Policy decisions are made before any language model is involved.  An alert is
opened on a sustained warning, escalated on a critical reading, deduplicated
while open, and cleared after two consecutive healthy ticks.  Acknowledgement
suppresses re-notification but does not hide escalation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Level = Literal["none", "warning", "critical"]

CLEAR_AFTER_TICKS = 2


@dataclass(frozen=True)
class AlertPolicy:
    warning_threshold: float
    critical_threshold: float
    cooldown_ticks: int = 6  # 30 simulated minutes at 5-minute steps
    clear_after_ticks: int = CLEAR_AFTER_TICKS

    def __post_init__(self) -> None:
        if self.critical_threshold < self.warning_threshold:
            raise ValueError("critical threshold must be >= warning threshold")


@dataclass
class AlertState:
    level: Level = "none"
    first_tick: int | None = None
    last_tick: int | None = None
    healthy_ticks: int = 0
    acknowledged: bool = False
    escalated: bool = False
    last_notified_tick: int | None = None
    last_closed_tick: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "first_tick": self.first_tick,
            "last_tick": self.last_tick,
            "healthy_ticks": self.healthy_ticks,
            "acknowledged": self.acknowledged,
            "escalated": self.escalated,
            "last_notified_tick": self.last_notified_tick,
        }


@dataclass
class AlertDecision:
    action: Literal["none", "open", "update", "escalate", "clear", "reopen"]
    level: Level
    notify: bool
    state: AlertState = field(default_factory=AlertState)

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "level": self.level,
            "notify": self.notify,
            "state": self.state.as_dict(),
        }


def process_reading(
    state: AlertState,
    probability: float,
    tick: int,
    policy: AlertPolicy,
) -> AlertDecision:
    """Advance one motor's alert state by one reading."""
    critical = probability >= policy.critical_threshold
    warning = probability >= policy.warning_threshold

    if critical:
        if state.level == "critical":
            return AlertDecision("update", "critical", notify=False, state=state)
        if state.level == "warning":
            state.level = "critical"
            state.escalated = True
            state.last_tick = tick
            state.last_notified_tick = tick
            return AlertDecision("escalate", "critical", notify=True, state=state)
        state.level = "critical"
        state.first_tick = tick
        state.last_tick = tick
        state.last_notified_tick = tick
        state.escalated = True
        state.acknowledged = False
        return AlertDecision("open", "critical", notify=True, state=state)

    if warning:
        state.healthy_ticks = 0
        if state.level == "critical":
            # Critical latches until an explicit clear; de-escalation is manual.
            return AlertDecision("update", "critical", notify=False, state=state)
        if state.level == "warning":
            state.last_tick = tick
            notify = bool(
                state.acknowledged
                and tick - (state.last_notified_tick or tick) >= policy.cooldown_ticks
            )
            if notify:
                state.last_notified_tick = tick
            return AlertDecision("update", "warning", notify=notify, state=state)
        if state.first_tick is not None and tick - state.first_tick < policy.cooldown_ticks:
            return AlertDecision("none", "none", notify=False, state=state)
        if (
            state.last_closed_tick is not None
            and tick - state.last_closed_tick < policy.cooldown_ticks
        ):
            return AlertDecision("none", "none", notify=False, state=state)

        state.level = "warning"
        state.first_tick = tick
        state.last_tick = tick
        state.last_notified_tick = tick
        state.acknowledged = False
        state.escalated = False
        return AlertDecision("open", "warning", notify=True, state=state)

    # Below the warning band.
    if state.level == "none":
        return AlertDecision("none", "none", notify=False, state=state)

    state.healthy_ticks += 1
    if state.healthy_ticks < policy.clear_after_ticks:
        return AlertDecision("update", state.level, notify=False, state=state)

    state.level = "none"
    state.last_closed_tick = tick
    state.first_tick = None
    state.last_tick = None
    state.last_notified_tick = None
    state.healthy_ticks = 0
    state.acknowledged = False
    state.escalated = False
    return AlertDecision("clear", "none", notify=False, state=state)
