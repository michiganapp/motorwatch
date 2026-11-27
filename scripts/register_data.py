"""Register the AI4I 2020 dataset: validate it and print a summary.

This is the first pipeline job.  It fails loudly if the CSV is missing,
misnamed, or missing any expected column, then prints the schema, dtypes,
missing-value counts and a short statistical summary.  The same summary is
written to ``reports/data_registration.json`` so later stages and the report can
cite it.

Usage:
    .venv/bin/python scripts/register_data.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_REGISTRATION_PATH, DATASET_PATH, FAILURE_MODES, TARGET  # noqa: E402
from src.data.load import load_raw  # noqa: E402
from src.data.validate import DataValidationError, validate_dataset  # noqa: E402

EXPECTED_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register(path: Path = DATASET_PATH) -> dict:
    print("=" * 74)
    print("MotorWatch — data registration and validation")
    print("=" * 74)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Expected the AI4I CSV in data/."
        )

    frame = load_raw(path)

    missing = [column for column in EXPECTED_COLUMNS if column not in frame.columns]
    unexpected = [column for column in frame.columns if column not in EXPECTED_COLUMNS]
    if missing:
        raise DataValidationError(f"Missing expected columns: {missing}")

    print(f"\nFile        : {path.relative_to(ROOT)}")
    print(f"Size        : {path.stat().st_size / 1024:.0f} KB")
    print(f"SHA-256     : {_sha256(path)[:32]}…")
    print(f"Shape       : {frame.shape[0]:,} rows × {frame.shape[1]} columns")
    print("\nSchema")
    print("-" * 74)
    for column in frame.columns:
        print(f"  {column:32s} {str(frame[column].dtype):10s} "
              f"missing={int(frame[column].isna().sum())}")
    if unexpected:
        print(f"\nExtra columns (kept, not required): {unexpected}")

    summary = validate_dataset(frame)

    print("\nValidation checks")
    print("-" * 74)
    print("  [PASS] all expected columns present")
    print("  [PASS] no duplicate or missing column names")
    print("  [PASS] no null values")
    print("  [PASS] target and failure-mode flags are binary")
    print("  [PASS] machine types are L / M / H")
    print("  [PASS] sensor values inside documented ranges")
    print("  [PASS] failure rate is plausible (0 < rate < 0.20)")

    print("\nSummary")
    print("-" * 74)
    print(f"  Rows                 : {summary['rows']:,}")
    print(f"  Failures             : {summary['failure_count']} "
          f"({summary['failure_rate']:.2%})")
    print(f"  Missing values       : {summary['missing_values']}")
    print(f"  Machine types        : {summary['machine_type_counts']}")
    print(f"  Failure modes        : {summary['failure_mode_counts']}")
    print(f"  Unique Product IDs   : {summary['unique_product_ids']:,}")
    print(f"  Timestamp column     : {summary['has_timestamp']}")
    print("\n  Numeric summary")
    print("  " + "-" * 72)
    for column, stats in summary["sensor_ranges"].items():
        print(
            f"  {column:30s} min {stats['min']:8.2f} · "
            f"mean {stats['mean']:8.2f} · max {stats['max']:8.2f}"
        )

    target_counts = frame[TARGET].value_counts().sort_index()
    record = {
        "registered_at": datetime.now(UTC).isoformat(),
        "path": str(path.relative_to(ROOT)),
        "sha256": _sha256(path),
        "size_kb": round(path.stat().st_size / 1024, 1),
        "expected_columns": EXPECTED_COLUMNS,
        "missing_columns": missing,
        "unexpected_columns": unexpected,
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "class_counts": {str(k): int(v) for k, v in target_counts.items()},
        "validation": summary,
        "checks_passed": True,
        "notes": summary["notes"],
    }
    DATA_REGISTRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_REGISTRATION_PATH.write_text(json.dumps(record, indent=2), encoding="utf-8")

    # Keep the linter honest about the imported constant used for the report.
    assert set(FAILURE_MODES).issubset(frame.columns)
    assert pd.api.types.is_numeric_dtype(frame[TARGET])

    print(f"\n  registration: {DATA_REGISTRATION_PATH.relative_to(ROOT)}")
    print("\nDataset registered successfully.")
    return record


def main() -> int:
    try:
        register()
    except (FileNotFoundError, DataValidationError) as exc:
        print(f"\nREGISTRATION FAILED: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
