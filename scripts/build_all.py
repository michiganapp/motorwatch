"""One-command build: validate → split → EDA → calibrated detection model.

Usage:
    python scripts/build_all.py
    python scripts/build_all.py --skip-eda
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eda import run_eda  # noqa: E402
from src.config import METRICS_PATH  # noqa: E402
from src.data.load import load_raw, save_splits  # noqa: E402
from src.data.split import assert_disjoint, make_splits, split_manifest  # noqa: E402
from src.data.validate import validate_dataset  # noqa: E402
from src.models.train_detection import train_detection  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build MotorWatch artifacts")
    parser.add_argument("--skip-eda", action="store_true", help="Skip EDA figure generation")
    args = parser.parse_args()

    print("=" * 72)
    print("MotorWatch — build (data → EDA → calibrated model)")
    print("=" * 72)

    print("\n[1/4] Loading and validating AI4I 2020...")
    df = load_raw()
    dataset_summary = validate_dataset(df)
    print(
        f"  {dataset_summary['rows']:,} rows · "
        f"{dataset_summary['failure_count']} failures "
        f"({dataset_summary['failure_rate']:.2%}) · "
        f"{dataset_summary['missing_values']} missing"
    )

    print("\n[2/4] Creating stratified 70/15/15 splits...")
    splits = make_splits(df)
    assert_disjoint(splits)
    manifest = split_manifest(splits)
    save_splits(splits, manifest)
    for name, info in manifest["splits"].items():
        print(
            f"  {name:10s} {info['rows']:5,} rows · "
            f"{info['failure_count']:3,} failures ({info['failure_rate']:.2%})"
        )

    if args.skip_eda:
        print("\n[3/4] EDA skipped (--skip-eda)")
    else:
        print("\n[3/4] Generating EDA figures...")
        eda = run_eda(df)
        print(f"  {len(eda['figures'])} figures written to reports/figures/")

    print("\n[4/4] Training, calibrating and explaining the detection model...")
    metrics = train_detection(
        splits["train"],
        splits["validation"],
        dataset_summary,
        manifest,
    )
    selected = metrics["selected_model"]
    validation = metrics["validation_at_threshold"]
    operating = metrics["operating_point"]
    print(
        f"  selected: {selected}\n"
        f"  threshold {operating['decision_threshold']:.3f} · "
        f"PR-AUC {validation['pr_auc']:.3f} · "
        f"ROC-AUC {validation['roc_auc']:.3f} · "
        f"precision {validation['precision']:.3f} · "
        f"recall {validation['recall']:.3f} · "
        f"F1 {validation['f1']:.3f} · "
        f"Brier {validation['brier']:.3f}"
    )
    print(f"  critical threshold {operating['critical_threshold']:.3f}")
    print(f"\n  metrics: {METRICS_PATH.relative_to(ROOT)}")
    print("\nBuild complete. Test set untouched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
