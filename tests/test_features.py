"""Feature engineering and leakage tests."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.config import DETECTION_FEATURES
from src.features.engineering import (
    add_engineered_features,
    assert_no_leakage,
    build_detection_features,
)


def test_engineered_formulas(small_df):
    out = add_engineered_features(small_df)
    row = out.iloc[0]

    assert row["temp_diff_k"] == pytest.approx(
        row["Process temperature [K]"] - row["Air temperature [K]"]
    )
    assert row["power_w"] == pytest.approx(
        row["Torque [Nm]"] * 2 * math.pi * row["Rotational speed [rpm]"] / 60
    )
    assert row["wear_torque"] == pytest.approx(
        row["Tool wear [min]"] * row["Torque [Nm]"]
    )
    assert row["wear_ratio"] == pytest.approx(row["Tool wear [min]"] / 240)


def test_type_one_hot_is_exclusive(small_df):
    out = add_engineered_features(small_df)
    one_hot = out[["type_L", "type_M", "type_H"]].sum(axis=1)
    assert (one_hot == 1).all()


def test_feature_matrix_has_expected_columns(small_df):
    X, y = build_detection_features(small_df)
    assert list(X.columns) == DETECTION_FEATURES
    assert len(X) == len(y)
    assert set(y.unique()).issubset({0, 1})


def test_forbidden_columns_raise():
    X = pd.DataFrame({"Machine failure": [0, 1]})
    with pytest.raises(AssertionError, match="Leakage"):
        assert_no_leakage(X)


def test_unknown_column_raises():
    X = pd.DataFrame({"not_a_feature": [1, 2]})
    with pytest.raises(AssertionError, match="Unexpected feature"):
        assert_no_leakage(X)
