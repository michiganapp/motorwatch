"""Leakage-safe stratified splits for the AI4I detection dataset."""

from __future__ import annotations

import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import SEED, TARGET, TEST_SIZE, VAL_SIZE


def _hash_ids(frame: pd.DataFrame) -> str:
    ids = ",".join(str(v) for v in sorted(frame["UDI"].tolist()))
    return hashlib.sha256(ids.encode("utf-8")).hexdigest()


def make_splits(df: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Return train/validation/test frames with a stratified 70/15/15 split.

    AI4I has no reusable machine identifier (all Product IDs are unique), so a
    random stratified split is the only defensible option.  The test set is
    created here but must not be used until final evaluation.
    """
    train, remainder = train_test_split(
        df,
        test_size=TEST_SIZE + VAL_SIZE,
        stratify=df[TARGET],
        random_state=seed,
    )
    # Split the remainder evenly into validation and test.
    validation, test = train_test_split(
        remainder,
        test_size=0.5,
        stratify=remainder[TARGET],
        random_state=seed,
    )
    return {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def assert_disjoint(splits: dict[str, pd.DataFrame]) -> None:
    """Raise if any UDI appears in more than one split."""
    seen: dict[int, str] = {}
    for name, frame in splits.items():
        for udi in frame["UDI"].tolist():
            if udi in seen:
                raise AssertionError(
                    f"UDI {udi} appears in both {seen[udi]} and {name}"
                )
            seen[udi] = name


def split_manifest(splits: dict[str, pd.DataFrame], seed: int = SEED) -> dict:
    """Describe the split for the report and reproducibility appendix."""
    total = sum(len(frame) for frame in splits.values())
    return {
        "seed": seed,
        "strategy": "stratified random (70/15/15) on Machine failure",
        "total_rows": total,
        "splits": {
            name: {
                "rows": int(len(frame)),
                "share": round(len(frame) / total, 4),
                "failure_count": int(frame[TARGET].sum()),
                "failure_rate": round(float(frame[TARGET].mean()), 4),
                "udi_sha256": _hash_ids(frame),
            }
            for name, frame in splits.items()
        },
        "notes": [
            "No group split is possible: all 10,000 Product IDs are unique.",
            "Test is frozen and must only be used for final evaluation.",
        ],
    }
