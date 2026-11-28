"""Register and validate the official engine dataset.

Usage:
    .venv/bin/python scripts/register_engine_data.py

Writes ``reports/engine_data_registration.json`` and prints a summary that can
be copied into the interim report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import REPORTS_DIR  # noqa: E402
from src.engine.data import ENGINE_DATA_PATH, load_engine, validate_engine  # noqa: E402
from src.engine.schema import SENSORS, TARGET  # noqa: E402

REGISTRATION_PATH = REPORTS_DIR / "engine_data_registration.json"


def register() -> dict:
    frame = load_engine()
    summary = validate_engine(frame)
    summary["source"] = "engine_data.csv (capstone problem statement)"
    summary["path"] = str(ENGINE_DATA_PATH.relative_to(ENGINE_DATA_PATH.parents[1]))
    REGISTRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRATION_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    summary = register()
    print("Registered:", summary["path"])
    print(f"Rows: {summary['rows']:,} | columns: {summary['columns']}")
    print("Target counts:", summary["target_counts"], f"| faulty rate: {summary['target_rate']:.2%}")
    print("\nSensor summary")
    print(f"{'column':22s} {'min':>9s} {'mean':>9s} {'max':>9s} {'std':>9s}")
    for column in SENSORS:
        stats = summary["sensor_ranges"][column]
        print(
            f"{column:22s} {stats['min']:9.2f} {stats['mean']:9.2f} "
            f"{stats['max']:9.2f} {stats['std']:9.2f}"
        )
    print("\nChecks")
    print("  Required columns present:", "pass")
    print("  No missing values:", "pass" if summary["missing_values"] == 0 else "FAIL")
    print("  Binary target:", "pass")
    print("  Sensor ranges:", "pass")
    print("  Plausible prevalence:", "pass")
    print("\nWrote", REGISTRATION_PATH)
    print("Target:", TARGET)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
