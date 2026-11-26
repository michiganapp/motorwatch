"""One-command build: validate → split → EDA → calibrated detection → early warning.

Usage:
    python scripts/build_all.py
    python scripts/build_all.py --skip-eda
    python scripts/build_all.py --skip-sim
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eda import run_eda  # noqa: E402
from src.config import (  # noqa: E402
    METRICS_PATH,
    SIM_EVENTS_PATH,
    SIM_METRICS_PATH,
    SIM_READINGS_PATH,
)
from src.data.load import load_raw, save_splits  # noqa: E402
from src.data.split import assert_disjoint, make_splits, split_manifest  # noqa: E402
from src.data.validate import validate_dataset  # noqa: E402
from src.models.train_detection import train_detection  # noqa: E402
from src.simulation.early_warning import run_early_warning  # noqa: E402
from src.simulation.simulator import simulate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build MotorWatch artifacts")
    parser.add_argument("--skip-eda", action="store_true", help="Skip EDA figure generation")
    parser.add_argument(
        "--skip-sim",
        action="store_true",
        help="Skip the simulator and early-warning model",
    )
    args = parser.parse_args()

    total = 4 if args.skip_sim else 5

    print("=" * 72)
    print("MotorWatch — build (data → EDA → calibrated detection → early warning)")
    print("=" * 72)

    print(f"\n[1/{total}] Loading and validating AI4I 2020...")
    df = load_raw()
    dataset_summary = validate_dataset(df)
    print(
        f"  {dataset_summary['rows']:,} rows · "
        f"{dataset_summary['failure_count']} failures "
        f"({dataset_summary['failure_rate']:.2%}) · "
        f"{dataset_summary['missing_values']} missing"
    )

    print(f"\n[2/{total}] Creating stratified 70/15/15 splits...")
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
        print(f"\n[3/{total}] EDA skipped (--skip-eda)")
    else:
        print(f"\n[3/{total}] Generating EDA figures...")
        eda = run_eda(df)
        print(f"  {len(eda['figures'])} figures written to reports/figures/")

    print(f"\n[4/{total}] Training, calibrating and explaining the detection model...")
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

    if not args.skip_sim:
        print(f"\n[5/{total}] Simulating ten-motor campaigns and training early warning...")
        readings, events, simulation_summary = simulate()
        SIM_READINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        readings.to_parquet(SIM_READINGS_PATH, index=False)
        events.to_parquet(SIM_EVENTS_PATH, index=False)
        print(
            f"  {simulation_summary['rows']:,} readings · "
            f"{simulation_summary['failures']} failures · "
            f"{simulation_summary['motor_count']} motors · "
            f"lead range {simulation_summary['lead_minutes']['min']}-"
            f"{simulation_summary['lead_minutes']['max']} min"
        )
        sim_metrics = run_early_warning(readings, events, simulation_summary)
        warning = sim_metrics["warning_model"]
        warning_events = warning["events"]
        detector_events = sim_metrics["baseline_detector"]["events"]
        print(
            f"  warning: {warning_events['detected']}/{warning_events['events']} events · "
            f"median lead {warning_events['lead_median_minutes']:.0f} min · "
            f"false alerts {warning_events['false_alerts_per_motor_hour']:.2f}/motor-hour"
        )
        print(
            f"  detector baseline: {detector_events['detected']}/{detector_events['events']} events · "
            f"median lead {detector_events['lead_median_minutes']:.0f} min"
        )
        print(f"\n  metrics: {SIM_METRICS_PATH.relative_to(ROOT)}")

    print("\nBuild complete. AI4I test set untouched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
