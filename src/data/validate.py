"""Dataset validation and summary statistics."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import (
    FAILURE_MODES,
    MACHINE_TYPES,
    RAW_SENSOR_FEATURES,
    TARGET,
)


class DataValidationError(ValueError):
    """Raised when the dataset violates a required invariant."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise DataValidationError(message)


def validate_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Validate schema, ranges and target integrity; return a summary dict.

    The checks are intentionally strict: a capstone demo should fail loudly on a
    bad input rather than silently produce misleading metrics.
    """
    _check(len(df) > 0, "Dataset is empty")
    _check(len(df) >= 1_000, f"Expected at least 1,000 rows, found {len(df)}")
    _check(df.columns.is_unique, "Duplicate column names found")

    required = {
        "UDI",
        "Product ID",
        "Type",
        *RAW_SENSOR_FEATURES,
        TARGET,
        *FAILURE_MODES,
    }
    missing = required.difference(df.columns)
    _check(not missing, f"Missing required columns: {sorted(missing)}")

    null_counts = df.isna().sum()
    _check(int(null_counts.sum()) == 0, f"Null values found: {null_counts[null_counts > 0].to_dict()}")

    _check(
        set(df[TARGET].unique()).issubset({0, 1}),
        f"{TARGET} must be binary 0/1",
    )
    for mode in FAILURE_MODES:
        _check(
            set(df[mode].unique()).issubset({0, 1}),
            f"{mode} must be binary 0/1",
        )

    _check(
        set(df["Type"].unique()).issubset(set(MACHINE_TYPES)),
        f"Unexpected machine types: {sorted(set(df['Type'].unique()) - set(MACHINE_TYPES))}",
    )

    # Sensor ranges from the AI4I 2020 documentation, widened slightly for safety.
    ranges = {
        "Air temperature [K]": (290.0, 310.0),
        "Process temperature [K]": (300.0, 320.0),
        "Rotational speed [rpm]": (1_000.0, 3_000.0),
        "Torque [Nm]": (0.0, 100.0),
        "Tool wear [min]": (0.0, 300.0),
    }
    for column, (low, high) in ranges.items():
        series = pd.to_numeric(df[column], errors="coerce")
        _check(series.notna().all(), f"{column} contains non-numeric values")
        _check(
            series.between(low, high).all(),
            f"{column} has values outside [{low}, {high}]",
        )

    failure_rate = float(df[TARGET].mean())
    _check(0.0 < failure_rate < 0.20, f"Implausible failure rate: {failure_rate:.3f}")

    summary: dict[str, Any] = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(null_counts.sum()),
        "failure_count": int(df[TARGET].sum()),
        "failure_rate": round(failure_rate, 4),
        "machine_type_counts": {k: int(v) for k, v in df["Type"].value_counts().items()},
        "failure_mode_counts": {m: int(df[m].sum()) for m in FAILURE_MODES},
        "sensor_ranges": {
            column: {
                "min": float(df[column].min()),
                "max": float(df[column].max()),
                "mean": round(float(df[column].mean()), 2),
                "std": round(float(df[column].std()), 2),
            }
            for column in RAW_SENSOR_FEATURES
        },
        "unique_product_ids": int(df["Product ID"].nunique()),
        "has_timestamp": any("time" in c.lower() or "date" in c.lower() for c in df.columns),
        "notes": [
            "AI4I 2020 has no timestamp column.",
            "Every Product ID is unique, so a group split by machine/run is impossible.",
            "Failure labels are generated from deterministic rules on the same sensors.",
        ],
    }
    return summary
