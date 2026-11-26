"""Population stability index and a gated retraining decision.

Drift is measured on model inputs and scores against a frozen training reference.
Retraining is never automatic: a candidate must improve validation PR-AUC by a
minimum margin without degrading Brier, and an admin/manager must approve.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

DRIFT_WARNING = 0.10
DRIFT_ALERT = 0.20
N_BINS = 10
MIN_PR_AUC_GAIN = 0.01


def psi(reference: Any, current: Any, n_bins: int = N_BINS) -> float:
    """Population stability index using quantile bins of the reference."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.size == 0 or current.size == 0:
        raise ValueError("PSI needs non-empty reference and current samples")

    edges = np.quantile(reference, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    if edges.size < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts = np.histogram(reference, bins=edges)[0].astype(float)
    cur_counts = np.histogram(current, bins=edges)[0].astype(float)
    ref_share = np.clip(ref_counts / ref_counts.sum(), 1e-6, None)
    cur_share = np.clip(cur_counts / cur_counts.sum(), 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def drift_status(value: float) -> Literal["stable", "warning", "alert"]:
    if value >= DRIFT_ALERT:
        return "alert"
    if value >= DRIFT_WARNING:
        return "warning"
    return "stable"


def retrain_gate(
    baseline: dict[str, float],
    candidate: dict[str, float],
    min_gain: float = MIN_PR_AUC_GAIN,
    approved: bool = False,
) -> dict[str, Any]:
    """Decide whether a candidate may be promoted.

    Improvement is judged on validation metrics only.  The test split is never
    an input to this decision.
    """
    gain = float(candidate.get("pr_auc", 0.0)) - float(baseline.get("pr_auc", 0.0))
    brier_change = float(candidate.get("brier", 1.0)) - float(baseline.get("brier", 1.0))
    reasons: list[str] = []

    if gain < min_gain:
        reasons.append(f"PR-AUC gain {gain:.4f} < required {min_gain:.4f}")
    if brier_change > 0:
        reasons.append(f"Brier worsened by {brier_change:.4f}")
    if not approved:
        reasons.append("no manager/admin approval")

    permitted = not reasons
    return {
        "decision": "promote" if permitted else "hold",
        "permitted": permitted,
        "pr_auc_gain": round(gain, 4),
        "brier_change": round(brier_change, 4),
        "min_gain": min_gain,
        "approved": approved,
        "reasons": reasons,
    }
