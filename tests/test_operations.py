"""Tests for the alert policy, persistence, roles, drift gates and agent layer."""

from __future__ import annotations

import pytest

from src.agents.explain import (
    build_explanation,
    llm_permitted,
    quality_report,
    validate_explanation,
)
from src.alerts.policy import AlertPolicy, AlertState, process_reading
from src.alerts.store import (
    ack_stats,
    acknowledge_alert,
    close_alert,
    list_alerts,
    list_audit,
    open_alert,
)
from src.auth.roles import assert_allowed, can
from src.monitoring.drift import drift_status, psi, retrain_gate

POLICY = AlertPolicy(warning_threshold=0.4, critical_threshold=0.8, cooldown_ticks=6)


def test_warning_opens_once_then_escalates_and_clears():
    state = AlertState()
    first = process_reading(state, 0.5, 10, POLICY)
    assert first.action == "open" and first.notify and first.level == "warning"

    second = process_reading(state, 0.55, 11, POLICY)
    assert second.action == "update" and not second.notify

    escalated = process_reading(state, 0.85, 12, POLICY)
    assert escalated.action == "escalate" and escalated.level == "critical"

    process_reading(state, 0.1, 13, POLICY)
    cleared = process_reading(state, 0.1, 14, POLICY)
    assert cleared.action == "clear" and cleared.level == "none"


def test_cooldown_prevents_immediate_reopen():
    state = AlertState()
    process_reading(state, 0.5, 10, POLICY)
    process_reading(state, 0.1, 11, POLICY)
    process_reading(state, 0.1, 12, POLICY)
    blocked = process_reading(state, 0.5, 13, POLICY)
    assert blocked.action == "none"
    reopened = process_reading(state, 0.5, 19, POLICY)
    assert reopened.action == "open"


def test_acknowledgement_re_notifies_after_cooldown():
    state = AlertState()
    process_reading(state, 0.5, 10, POLICY)
    state.acknowledged = True
    quiet = process_reading(state, 0.5, 11, POLICY)
    assert not quiet.notify
    loud = process_reading(state, 0.5, 20, POLICY)
    assert loud.notify


def test_alert_store_persists_transitions(tmp_path):
    db = tmp_path / "alerts.db"
    alert_id = open_alert("M-03", "warning", 0.62, 17, actor="alice", role="engineer", path=db)
    assert acknowledge_alert(alert_id, "bob", "manager", path=db)
    assert not acknowledge_alert(alert_id, "bob", "manager", path=db)
    assert close_alert("M-03", actor="bob", role="manager", path=db) == 1

    alerts = list_alerts(path=db)
    assert alerts[0]["motor_id"] == "M-03"
    assert alerts[0]["acknowledged"] == 1 and alerts[0]["closed_at"]
    assert ack_stats(path=db) == {"total": 1, "acknowledged": 1, "closed": 1}
    assert len(list_audit(path=db)) == 3


def test_roles_are_enforced_server_side():
    assert can("viewer", "view")
    assert not can("viewer", "acknowledge")
    assert can("engineer", "acknowledge")
    assert not can("engineer", "approve_retrain")
    assert can("manager", "approve_retrain")
    assert can("admin", "manage_users")
    with pytest.raises(PermissionError):
        assert_allowed("viewer", "manage_users")


def test_psi_detects_shift_and_retrain_gate_requires_approval():
    import numpy as np

    rng = np.random.default_rng(11)
    reference = rng.normal(0, 1, 2000)
    stable = rng.normal(0, 1, 2000)
    shifted = rng.normal(3, 1, 2000)

    assert psi(reference, stable) < 0.1
    assert psi(reference, shifted) > 0.2
    assert drift_status(psi(reference, shifted)) == "alert"

    baseline = {"pr_auc": 0.90, "brier": 0.01}
    better = {"pr_auc": 0.93, "brier": 0.009}
    gate = retrain_gate(baseline, better, approved=False)
    assert gate["decision"] == "hold"
    assert "no manager/admin approval" in gate["reasons"]
    assert retrain_gate(baseline, better, approved=True)["decision"] == "promote"
    assert retrain_gate(baseline, {"pr_auc": 0.905, "brier": 0.02}, approved=True)[
        "decision"
    ] == "hold"


def test_agent_explanations_are_schema_valid_and_grounded():
    metrics = {"validation_at_threshold": {"pr_auc": 0.9251}}
    explanation = build_explanation(
        "How well does the detector rank failures?",
        metrics,
        tier=1,
        evidence_keys=[("Validation PR-AUC", "validation_at_threshold.pr_auc")],
        limitations=["Validation only."],
    )
    assert explanation["valid"] and validate_explanation(explanation)
    assert quality_report(explanation, metrics)["grounded"]
    assert not llm_permitted()
    assert "real-data" in explanation["answer"]


def test_agent_rejects_unsupported_claims():
    payload = {
        "question": "q",
        "answer": "This is a field-validated early warning system.",
        "evidence": [{"label": "x", "key": "x", "value": 1, "tier": 1}],
        "tier": 1,
        "limitations": ["One."],
        "source": "template",
    }
    assert not validate_explanation(payload)
