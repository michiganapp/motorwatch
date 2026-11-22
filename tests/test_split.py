"""Split integrity and leakage tests."""

from __future__ import annotations

from src.config import SEED, TARGET
from src.data.split import assert_disjoint, make_splits, split_manifest


def test_split_sizes_and_stratification(raw_df):
    splits = make_splits(raw_df)
    total = len(raw_df)
    assert abs(len(splits["train"]) / total - 0.70) < 0.01
    assert abs(len(splits["validation"]) / total - 0.15) < 0.01
    assert abs(len(splits["test"]) / total - 0.15) < 0.01
    for frame in splits.values():
        assert 0.02 < frame[TARGET].mean() < 0.05


def test_splits_are_disjoint(raw_df):
    splits = make_splits(raw_df)
    assert_disjoint(splits)  # must not raise
    all_ids: set[int] = set()
    for frame in splits.values():
        all_ids.update(frame["UDI"].tolist())
    assert len(all_ids) == len(raw_df)


def test_split_is_deterministic(raw_df):
    first = make_splits(raw_df, seed=SEED)
    second = make_splits(raw_df, seed=SEED)
    for name in first:
        assert first[name]["UDI"].tolist() == second[name]["UDI"].tolist()


def test_manifest_contains_hashes(raw_df):
    manifest = split_manifest(make_splits(raw_df))
    for info in manifest["splits"].values():
        assert len(info["udi_sha256"]) == 64
    assert manifest["total_rows"] == len(raw_df)
