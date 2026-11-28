"""Tests for the official engine dataset pipeline."""

from __future__ import annotations

import pytest

from src.engine.data import (
    clean_engine,
    engine_manifest,
    load_engine,
    load_engine_splits,
    make_engine_splits,
    save_engine_splits,
    validate_engine,
)
from src.engine.features import build_engine_features
from src.engine.schema import FEATURES, REQUIRED_COLUMNS, SENSORS, TARGET
from src.engine.train import model_grids


@pytest.fixture(scope="module")
def engine_frame():
    return load_engine()


def test_schema_is_complete(engine_frame):
    assert all(column in engine_frame.columns for column in REQUIRED_COLUMNS)
    assert engine_frame[TARGET].isin([0, 1]).all()
    assert engine_frame[SENSORS].notna().all().all()


def test_registration_flags_one_sensor_fault(engine_frame):
    summary = validate_engine(engine_frame)
    assert summary["rows"] == 19_535
    assert summary["target_rate"] == pytest.approx(0.6305, abs=0.001)
    assert "Coolant temp" in summary["range_violations"]
    assert summary["range_violations"]["Coolant temp"]["count"] == 1


def test_cleaning_removes_only_the_implausible_reading(engine_frame):
    cleaned, report = clean_engine(engine_frame)
    assert report["removed_outliers"] == 1
    assert len(cleaned) == 19_534
    assert cleaned["Coolant temp"].max() <= 120


def test_splits_are_stratified_and_documented(engine_frame):
    cleaned, _ = clean_engine(engine_frame)
    splits = make_engine_splits(cleaned)
    manifest = engine_manifest(splits)
    assert sum(len(frame) for frame in splits.values()) == len(cleaned)
    for name, frame in splits.items():
        assert frame[TARGET].mean() == pytest.approx(cleaned[TARGET].mean(), abs=0.01)
        assert len(manifest["splits"][name]["sha256"]) == 64


def test_features_exclude_target_and_are_finite(engine_frame):
    X, y = build_engine_features(engine_frame)
    assert list(X.columns) == FEATURES
    assert TARGET not in X.columns
    assert len(X) == len(y)
    assert X.notna().all().all()


def test_persisted_splits_are_loadable(tmp_path):
    # Splits are gitignored, so a fresh clone must create them before loading.
    raw = load_engine()
    cleaned, _ = clean_engine(raw)
    splits = make_engine_splits(cleaned)
    save_engine_splits(splits, engine_manifest(splits), tmp_path)
    loaded = load_engine_splits(tmp_path)
    assert set(loaded) == {"train", "validation", "test"}
    assert all(len(frame) > 0 for frame in loaded.values())


def test_three_approved_model_families():
    grids = model_grids()
    assert set(grids) == {"Random Forest", "Gradient Boosting", "HistGradientBoosting"}
    assert all(len(grid) == 3 for _, grid in grids.values())
