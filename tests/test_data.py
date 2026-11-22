"""Dataset validation tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.validate import DataValidationError, validate_dataset


def test_dataset_valid(raw_df):
    summary = validate_dataset(raw_df)
    assert summary["rows"] == 10_000
    assert summary["columns"] == 14
    assert summary["missing_values"] == 0
    assert summary["failure_count"] == 339
    assert 0.03 < summary["failure_rate"] < 0.04
    assert summary["unique_product_ids"] == 10_000
    assert summary["has_timestamp"] is False


def test_missing_column_rejected(raw_df):
    broken = raw_df.drop(columns=["Torque [Nm]"])
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_dataset(broken)


def test_null_rejected(raw_df):
    broken = raw_df.copy()
    broken.loc[0, "Torque [Nm]"] = None
    with pytest.raises(DataValidationError, match="Null values"):
        validate_dataset(broken)


def test_non_binary_target_rejected(raw_df):
    broken = raw_df.copy()
    broken.loc[0, "Machine failure"] = 2
    with pytest.raises(DataValidationError, match="binary"):
        validate_dataset(broken)


def test_out_of_range_sensor_rejected(raw_df):
    broken = raw_df.copy()
    broken.loc[0, "Torque [Nm]"] = 500
    with pytest.raises(DataValidationError, match="outside"):
        validate_dataset(broken)


def test_empty_rejected():
    with pytest.raises(DataValidationError, match="empty"):
        validate_dataset(pd.DataFrame())
