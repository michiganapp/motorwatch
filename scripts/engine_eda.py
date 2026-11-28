"""Generate the engine EDA figures and summary.

Usage:
    .venv/bin/python scripts/engine_eda.py

Writes ``reports/engine_eda_summary.json`` and the Figure 1–5 PNGs under
``reports/figures/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.data import load_engine  # noqa: E402
from src.engine.eda import run_engine_eda  # noqa: E402


def main() -> int:
    frame = load_engine()
    frame = frame[frame["Coolant temp"] <= 120].reset_index(drop=True)
    summary = run_engine_eda(frame)
    print(f"Rows: {summary['rows']:,} | faulty rate: {summary['target_rate']:.2%}")
    print("\nCorrelation with condition")
    for column, value in summary["correlation_with_target"].items():
        print(f"  {column:22s} {value:+.3f}")
    print("\nFigures")
    for figure in summary["figures"]:
        print(" ", figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
