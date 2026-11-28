"""Feature engineering for the engine dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.engine.schema import FEATURES, TARGET


def add_engine_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add physically motivated ratios and differences."""
    out = frame.copy()

    out["temp_diff"] = out["Coolant temp"] - out["lub oil temp"]
    out["fuel_coolant_ratio"] = out["Fuel pressure"] / np.clip(
        out["Coolant pressure"], 0.01, None
    )
    out["oil_fuel_ratio"] = out["Lub oil pressure"] / np.clip(
        out["Fuel pressure"], 0.01, None
    )
    out["rpm_per_oil_pressure"] = out["Engine rpm"] / np.clip(
        out["Lub oil pressure"], 0.01, None
    )
    return out


def build_engine_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    enriched = add_engine_features(frame)
    missing = [column for column in FEATURES if column not in enriched.columns]
    if missing:
        raise ValueError(f"Feature engineering did not produce: {missing}")

    X = enriched[FEATURES].copy()
    y = enriched[TARGET].astype(int).copy()

    forbidden = {TARGET}
    leaked = forbidden.intersection(X.columns)
    if leaked:
        raise AssertionError(f"Leakage: {sorted(leaked)}")
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Feature matrix contains non-finite values")
    return X, y
