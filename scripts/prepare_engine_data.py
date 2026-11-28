"""Clean the engine dataset and persist stratified train/validation/test splits.

Usage:
    .venv/bin/python scripts/prepare_engine_data.py

Writes the three split CSVs and ``split_manifest.json`` under
``data/processed/engine/``. In CI the same directory is uploaded as the
``motorwatch-engine-splits`` workflow artifact.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import SEED  # noqa: E402
from src.engine.data import (  # noqa: E402
    ENGINE_PROCESSED_DIR,
    clean_engine,
    engine_manifest,
    load_engine,
    make_engine_splits,
    save_engine_splits,
)


def prepare() -> dict:
    raw = load_engine()
    clean, cleaning = clean_engine(raw)
    splits = make_engine_splits(clean, seed=SEED)
    manifest = engine_manifest(splits, seed=SEED)
    manifest["cleaning"] = cleaning
    save_engine_splits(splits, manifest)
    return manifest


def main() -> int:
    manifest = prepare()
    print("Cleaning:", manifest["cleaning"])
    print("\nSplits")
    for name, split in manifest["splits"].items():
        print(
            f"  {name:11s} rows={split['rows']:5d} share={split['share']:.1%} "
            f"faulty={split['faulty']:5d} rate={split['faulty_rate']:.1%}"
        )
    print("\nStrategy:", manifest["strategy"])
    print("Seed:", manifest["seed"])
    print("Wrote", ENGINE_PROCESSED_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
