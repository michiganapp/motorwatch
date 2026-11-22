"""Feature engineering for the detection model.

The formulas mirror the physical quantities used by the AI4I generative rules:
temperature difference, mechanical power, wear-torque load and a normalised wear
ratio.  Rolling features for early warning live in the simulator/early-warning
module so they cannot accidentally be used on unordered detection rows.
"""

from __future__ import annotations

import math

import pandas as pd

from src.config import (
    DETECTION_FEATURES,
    ENGINEERED_FEATURES,
    FORBIDDEN_FEATURES,
    MACHINE_TYPES,
    RAW_SENSOR_FEATURES,
    TARGET,
    TYPE_FEATURES,
)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with derived sensor features and type one-hot columns."""
    out = df.copy()

    out["temp_diff_k"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["power_w"] = (
        out["Torque [Nm]"] * 2.0 * math.pi * out["Rotational speed [rpm]"] / 60.0
    )
    out["wear_torque"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    out["rpm_torque"] = out["Rotational speed [rpm]"] * out["Torque [Nm]"]
    out["wear_ratio"] = out["Tool wear [min]"] / 240.0

    for machine_type in MACHINE_TYPES:
        out[f"type_{machine_type}"] = (out["Type"] == machine_type).astype(int)

    return out


def build_detection_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return the detection feature matrix and binary target."""
    enriched = add_engineered_features(df)
    missing = [c for c in DETECTION_FEATURES if c not in enriched.columns]
    if missing:
        raise ValueError(f"Feature engineering did not produce: {missing}")

    X = enriched[DETECTION_FEATURES].copy()
    y = enriched[TARGET].astype(int).copy()

    assert_no_leakage(X)
    return X, y


def assert_no_leakage(X: pd.DataFrame) -> None:
    """Fail if an identifier, target or failure-mode column leaks into X."""
    forbidden = set(FORBIDDEN_FEATURES).intersection(X.columns)
    if forbidden:
        raise AssertionError(f"Leakage: forbidden columns in features: {sorted(forbidden)}")

    expected = set(RAW_SENSOR_FEATURES) | set(ENGINEERED_FEATURES) | set(TYPE_FEATURES)
    unexpected = set(X.columns) - expected
    if unexpected:
        raise AssertionError(f"Unexpected feature columns: {sorted(unexpected)}")
