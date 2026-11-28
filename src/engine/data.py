"""Load, validate, clean and split the engine dataset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, PROCESSED_DIR, SEED
from src.engine.schema import (
    MAX_COOLANT_TEMP,
    RANGES,
    REQUIRED_COLUMNS,
    SENSORS,
    TARGET,
)

ENGINE_DATA_PATH = DATA_DIR / "engine_data.csv"
ENGINE_PROCESSED_DIR = PROCESSED_DIR / "engine"
ENGINE_MANIFEST_PATH = ENGINE_PROCESSED_DIR / "split_manifest.json"


class EngineDataError(ValueError):
    """Raised when the engine dataset violates a required invariant."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise EngineDataError(message)


def load_engine(path: Path | str = ENGINE_DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Engine dataset not found at {path}")
    frame = pd.read_csv(path)
    frame.columns = [column.strip() for column in frame.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    _check(not missing, f"Missing required columns: {missing}")
    return frame


def validate_engine(frame: pd.DataFrame) -> dict[str, Any]:
    """Validate schema, ranges and target; return a JSON-serialisable summary."""
    _check(len(frame) > 0, "Dataset is empty")
    _check(frame.columns.is_unique, "Duplicate column names found")
    _check(not frame[REQUIRED_COLUMNS].isna().any().any(), "Null values found")
    _check(set(frame[TARGET].unique()).issubset({0, 1}), "Target must be binary 0/1")

    violations: dict[str, dict[str, Any]] = {}
    for column in SENSORS:
        series = pd.to_numeric(frame[column], errors="coerce")
        _check(series.notna().all(), f"{column} contains non-numeric values")
        low, high = RANGES[column]
        outside = ~series.between(low, high)
        count = int(outside.sum())
        if count:
            violations[column] = {
                "count": count,
                "share": round(count / len(frame), 6),
                "values": [round(float(value), 3) for value in series[outside].head(5)],
            }
        # A handful of sensor dropouts is expected; a systematic breach is not.
        _check(
            count / len(frame) <= 0.001,
            f"{column} has {count} values outside [{low}, {high}]",
        )

    rate = float(frame[TARGET].mean())
    _check(0.20 < rate < 0.80, f"Implausible target rate: {rate:.3f}")

    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "missing_values": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "target_counts": {str(k): int(v) for k, v in frame[TARGET].value_counts().items()},
        "target_rate": round(rate, 4),
        "sensor_ranges": {
            column: {
                "min": float(frame[column].min()),
                "max": float(frame[column].max()),
                "mean": round(float(frame[column].mean()), 3),
                "std": round(float(frame[column].std()), 3),
            }
            for column in SENSORS
        },
        "range_violations": violations,
        "notes": [
            "1 = faulty and 0 = healthy, following the problem statement.",
            "The dataset has no timestamp or engine identifier.",
            "One coolant-temperature reading above 120 C is treated as a sensor fault.",
        ],
    }


def clean_engine(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove implausible sensor readings and exact duplicates."""
    before = len(frame)
    cleaned = frame[frame["Coolant temp"] <= MAX_COOLANT_TEMP].copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    report = {
        "rows_before": before,
        "rows_after": int(len(cleaned)),
        "removed_outliers": int(before - len(frame[frame["Coolant temp"] <= MAX_COOLANT_TEMP])),
        "removed_duplicates": int(
            len(frame[frame["Coolant temp"] <= MAX_COOLANT_TEMP]) - len(cleaned)
        ),
        "rule": f"Coolant temp <= {MAX_COOLANT_TEMP} C and exact duplicates removed",
    }
    return cleaned, report


def _hash_rows(frame: pd.DataFrame) -> str:
    payload = frame[SENSORS + [TARGET]].round(6).to_csv(index=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_engine_splits(
    frame: pd.DataFrame,
    seed: int = SEED,
    test_size: float = 0.15,
    val_size: float = 0.15,
) -> dict[str, pd.DataFrame]:
    train, remainder = train_test_split(
        frame,
        test_size=test_size + val_size,
        stratify=frame[TARGET],
        random_state=seed,
    )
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


def save_engine_splits(
    splits: dict[str, pd.DataFrame],
    manifest: dict[str, Any],
    directory: Path = ENGINE_PROCESSED_DIR,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(directory / f"{name}.csv", index=False)
    (directory / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def engine_manifest(
    splits: dict[str, pd.DataFrame],
    seed: int = SEED,
) -> dict[str, Any]:
    total = sum(len(frame) for frame in splits.values())
    return {
        "seed": seed,
        "strategy": "stratified random 70/15/15 on Engine Condition",
        "total_rows": total,
        "splits": {
            name: {
                "rows": int(len(frame)),
                "share": round(len(frame) / total, 4),
                "faulty": int(frame[TARGET].sum()),
                "faulty_rate": round(float(frame[TARGET].mean()), 4),
                "sha256": _hash_rows(frame),
            }
            for name, frame in splits.items()
        },
        "notes": [
            "The dataset has no engine identifier, so a random stratified split is used.",
            "The test split is frozen and evaluated once for the final report.",
        ],
    }


def load_engine_splits(directory: Path = ENGINE_PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    paths = {name: directory / f"{name}.csv" for name in ("train", "validation", "test")}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Engine splits missing: {missing}")
    return {name: pd.read_csv(path) for name, path in paths.items()}
