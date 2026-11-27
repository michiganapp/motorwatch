"""Data preparation job: clean the registered dataset and persist the splits.

Reads ``data/ai4i2020.csv``, removes non-predictive identifier columns, keeps a
stratified 70/15/15 train/validation/test split, and writes the three CSVs plus
a manifest to ``data/processed/``.  CI uploads those files as the
``motorwatch-splits`` workflow artifact that the model job downloads.

Usage:
    .venv/bin/python scripts/prepare_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    DATASET_PATH,
    PROCESSED_DIR,
    SPLIT_MANIFEST_PATH,
    TARGET,
)
from src.data.load import load_raw, save_splits  # noqa: E402
from src.data.split import assert_disjoint, make_splits, split_manifest  # noqa: E402
from src.data.validate import validate_dataset  # noqa: E402

# ``Product ID`` is a label, not a sensor; ``UDI`` is retained as the row key
# used by the frozen-split hash so the test set can be verified later.
DROP_COLUMNS = ["Product ID"]


def prepare(path: Path = DATASET_PATH) -> dict:
    print("=" * 74)
    print("MotorWatch — data preparation")
    print("=" * 74)

    frame = load_raw(path)
    validate_dataset(frame)

    dropped = [column for column in DROP_COLUMNS if column in frame.columns]
    cleaned = frame.drop(columns=dropped)
    print(f"\nLoaded   : {path.relative_to(ROOT)} ({len(frame):,} rows)")
    print(f"Dropped  : {dropped or 'none'} (identifiers carry no sensor signal)")
    print(f"Remaining: {cleaned.shape[1]} columns")

    splits = make_splits(cleaned)
    assert_disjoint(splits)
    manifest = split_manifest(splits)
    save_splits(splits, manifest)

    print("\nSplit summary")
    print("-" * 74)
    for name, info in manifest["splits"].items():
        print(
            f"  {name:11s} {info['rows']:5,} rows · "
            f"{info['failure_count']:3,} failures "
            f"({info['failure_rate']:.2%}) · sha256 {info['udi_sha256'][:12]}…"
        )

    print("\nArtifacts")
    print("-" * 74)
    for name in splits:
        print(f"  {PROCESSED_DIR.relative_to(ROOT)}/{name}.csv")
    print(f"  {SPLIT_MANIFEST_PATH.relative_to(ROOT)}")

    assert int(cleaned[TARGET].sum()) == int(frame[TARGET].sum())
    assert isinstance(json.loads(SPLIT_MANIFEST_PATH.read_text()), dict)
    print("\nData preparation complete.")
    return manifest


def main() -> int:
    prepare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
