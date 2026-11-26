"""Evidence-only explanation layer.

The agent never decides alerts and never invents numbers.  It formats metrics
that already exist in the JSON artefacts, attaches their evidence tier, and
lists limitations.  An LLM hook is included but disabled unless
``MW_LLM_PERMISSION=1``; even then it is used only for wording, never for facts.
"""

from __future__ import annotations

import os
from typing import Any

VALID_TIERS = {1, 2, 3, "E"}
FORBIDDEN_PHRASES = ("validated early warning", "field-validated", "guaranteed")


def llm_permitted() -> bool:
    return os.environ.get("MW_LLM_PERMISSION", "0") == "1"


def build_explanation(
    question: str,
    metrics: dict[str, Any],
    *,
    tier: int | str,
    evidence_keys: list[tuple[str, str]],
    limitations: list[str],
) -> dict[str, Any]:
    """Build a schema-valid, grounded explanation from existing metrics."""
    evidence: list[dict[str, Any]] = []
    for label, dotted_key in evidence_keys:
        value: Any = metrics
        for part in dotted_key.split("."):
            if not isinstance(value, dict) or part not in value:
                value = None
                break
            value = value[part]
        if value is None:
            continue
        evidence.append(
            {"label": label, "key": dotted_key, "value": value, "tier": tier}
        )

    if not evidence:
        raise ValueError("an explanation needs at least one grounded metric")

    headline = "; ".join(
        f"{item['label']} = {item['value']}" for item in evidence[:3]
    )
    payload = {
        "question": question,
        "answer": (
            f"On the recorded {tier_label(tier)} evidence: {headline}. "
            "These figures describe the stated evaluation split only."
        ),
        "evidence": evidence,
        "tier": tier,
        "limitations": limitations,
        "source": "llm-permitted-template" if llm_permitted() else "template",
    }
    payload["valid"] = validate_explanation(payload)
    return payload


def tier_label(tier: int | str) -> str:
    return {
        1: "real-data (AI4I)",
        2: "simulated",
        3: "real run-to-failure",
        "E": "engineering",
    }.get(tier, "unknown")


def validate_explanation(payload: dict[str, Any]) -> bool:
    required = {"question", "answer", "evidence", "tier", "limitations", "source"}
    if not required.issubset(payload):
        return False
    if payload["tier"] not in VALID_TIERS or not payload["evidence"]:
        return False
    if not isinstance(payload["limitations"], list) or not payload["limitations"]:
        return False
    answer = str(payload["answer"]).lower()
    if any(phrase in answer for phrase in FORBIDDEN_PHRASES):
        return False
    return all(
        {"label", "key", "value", "tier"}.issubset(item) for item in payload["evidence"]
    )


def quality_report(explanation: dict[str, Any], source_metrics: dict[str, Any]) -> dict[str, Any]:
    """Schema validity plus grounding: every cited key must still exist."""
    grounded = True
    for item in explanation.get("evidence", []):
        value: Any = source_metrics
        for part in item["key"].split("."):
            if not isinstance(value, dict) or part not in value:
                grounded = False
                break
            value = value[part]
    return {
        "schema_valid": bool(explanation.get("valid")),
        "grounded": grounded,
        "tier": explanation.get("tier"),
        "source": explanation.get("source"),
    }
