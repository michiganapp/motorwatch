"""Loading and persisting the AI4I 2020 dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import (
    PROCESSED_DIR,
    RAW_DATA,
    SPLIT_MANIFEST_PATH,
    TARGET,
)


def load_raw(path: Path | str = RAW_DATA) -> pd.DataFrame:
    """Load the raw AI4I CSV and normalise the BOM-prefixed first column."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Extract ai4i2020.csv from the AI4I 2020 zip into data/raw/."
        )

    df = pd.read_csv(path)
    # The UCI file starts with a UTF-8 BOM on the first header.
    df.columns = [c.replace("\ufeff", "").strip() for c in df.columns]

    expected = {
        "UDI",
        "Product ID",
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        TARGET,
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    }
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    return df


def save_splits(splits: dict[str, pd.DataFrame], manifest: dict) -> None:
    """Persist split CSVs and a manifest for reproducibility."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)

    SPLIT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_splits() -> dict[str, pd.DataFrame]:
    """Load persisted splits, raising a helpful error if build_all has not run."""
    names = ("train", "validation", "test")
    paths = {name: PROCESSED_DIR / f"{name}.csv" for name in names}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Split files are missing. Run `python scripts/build_all.py` first. "
            f"Missing: {missing}"
        )
    return {name: pd.read_csv(path) for name, path in paths.items()}
