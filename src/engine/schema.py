"""Schema for the official engine predictive-maintenance dataset.

The column names are kept exactly as supplied in ``engine_data.csv`` (including
the lower-case ``lub oil temp``) so the registered file and the report agree.
"""

from __future__ import annotations

TARGET = "Engine Condition"

SENSORS = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
]

REQUIRED_COLUMNS = [*SENSORS, TARGET]

# Plausible operating ranges, widened slightly around the observed data.
# The single 195.5 C coolant reading is treated as a sensor fault and removed.
RANGES = {
    "Engine rpm": (0.0, 2_500.0),
    "Lub oil pressure": (0.0, 10.0),
    "Fuel pressure": (0.0, 25.0),
    "Coolant pressure": (0.0, 10.0),
    "lub oil temp": (60.0, 100.0),
    "Coolant temp": (55.0, 120.0),
}

MAX_COOLANT_TEMP = 120.0

ENGINEERED_FEATURES = [
    "temp_diff",
    "fuel_coolant_ratio",
    "oil_fuel_ratio",
    "rpm_per_oil_pressure",
]

FEATURES = [*SENSORS, *ENGINEERED_FEATURES]

TARGET_LABELS = {0: "Healthy", 1: "Faulty"}
