"""Central configuration for the MotorWatch capstone.

All paths are relative to the repository root so the project works from any
working directory.  Keep thresholds and seeds here; do not scatter magic numbers.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = ROOT / "data"
# Canonical registered dataset location required by the interim rubric.
DATASET_PATH = DATA_DIR / "ai4i2020.csv"
# Archived copy of the original download, kept for provenance.
RAW_DATA = DATA_DIR / "raw" / "ai4i2020.csv"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
DEMO_DIR = DATA_DIR / "demo"
LOCAL_DIR = DATA_DIR / "local"

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MLFLOW_DIR = ROOT / "mlruns"

METRICS_PATH = REPORTS_DIR / "metrics.json"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"
SPLIT_MANIFEST_PATH = PROCESSED_DIR / "split_manifest.json"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
CALIBRATED_MODEL_PATH = MODELS_DIR / "detection_calibrated.joblib"
TUNED_MODEL_PATH = MODELS_DIR / "detection_tuned.joblib"
TUNING_RESULTS_PATH = REPORTS_DIR / "tuning_results.json"
DATA_REGISTRATION_PATH = REPORTS_DIR / "data_registration.json"
SIM_METRICS_PATH = REPORTS_DIR / "simulation_metrics.json"
FINAL_METRICS_PATH = REPORTS_DIR / "final_metrics.json"
SIM_READINGS_PATH = PROCESSED_DIR / "simulated_readings.parquet"
SIM_EVENTS_PATH = PROCESSED_DIR / "simulated_events.parquet"
WARNING_CARD_PATH = MODELS_DIR / "early_warning_card.json"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # fraction of the full dataset

# ---------------------------------------------------------------------------
# Data schema
# ---------------------------------------------------------------------------
TARGET = "Machine failure"
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLUMNS = ["UDI", "Product ID"]
MACHINE_TYPE_COLUMN = "Type"
MACHINE_TYPES = ["L", "M", "H"]

RAW_SENSOR_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

ENGINEERED_FEATURES = [
    "temp_diff_k",
    "power_w",
    "wear_torque",
    "rpm_torque",
    "wear_ratio",
]

TYPE_FEATURES = ["type_L", "type_M", "type_H"]

DETECTION_FEATURES = RAW_SENSOR_FEATURES + ENGINEERED_FEATURES + TYPE_FEATURES

# Columns that must never appear in the model feature matrix.
FORBIDDEN_FEATURES = [TARGET, *FAILURE_MODES, *ID_COLUMNS]

# ---------------------------------------------------------------------------
# Decision thresholds (initial; recalibrated on validation in Week 2)
# ---------------------------------------------------------------------------
WARNING_THRESHOLD = 0.40
CRITICAL_THRESHOLD = 0.75
DECISION_THRESHOLD = 0.50

# Week 2 operating-point targets, chosen on the validation split.
TARGET_RECALL = 0.80
TARGET_CRITICAL_PRECISION = 0.98
CRITICAL_RECALL_FLOOR = 0.50

# ---------------------------------------------------------------------------
# MLOps
# ---------------------------------------------------------------------------
MLFLOW_EXPERIMENT = "motorwatch-detection"
MLFLOW_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"

# ---------------------------------------------------------------------------
# Operational constants
# ---------------------------------------------------------------------------
SIM_STEP_MINUTES = 5
WALL_TICK_SECONDS = 1.6
EARLY_WARNING_HORIZON_TICKS = 12  # one simulated hour

# ---------------------------------------------------------------------------
# Simulator (Tier 2 evidence)
# ---------------------------------------------------------------------------
SIM_MOTORS = 10
SIM_TICKS = 2000  # ~7 simulated days per run at 5-minute steps
SIM_RUNS = {"train": 12, "validation": 2, "test": 2}
SIM_LEAD_TICKS = (72, 288)  # degradation runs for 6-24 simulated hours
WARNING_MODEL_PATH = MODELS_DIR / "early_warning.joblib"
