"""Official MotorWatch predictor.

This page is the rubric-facing Streamlit app: it loads the committed engine
model, collects six sensor inputs, saves them into a pandas DataFrame, applies the
same feature engineering used in training, and shows a prediction with a
plain-language recommendation.

Run with:

    .venv/bin/streamlit run app.py

or open the "Predict" page in the sidebar of the deployed app.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.engine.features import add_engine_features
from src.engine.schema import FEATURES, TARGET, TARGET_LABELS

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "engine_best.joblib"
METRICS_PATH = ROOT / "reports" / "engine_metrics.json"

st.set_page_config(page_title="MotorWatch | Predict", page_icon="🔧", layout="wide")

st.title("MotorWatch — engine condition predictor")
st.caption(
    "Official capstone model · trained on `engine_data.csv` · "
    "decision aid only, not an autonomous controller"
)

st.info(
    "These six readings are passed to the committed model exactly as a single-row "
    "DataFrame. The model has moderate ranking quality (validation ROC-AUC 0.698) "
    "and its probabilities are not calibrated, so treat the result as a prompt for "
    "inspection rather than a verified failure diagnosis.",
    icon="ℹ️",
)

with st.sidebar:
    st.header("Operating point")
    default_threshold = 0.4262
    if METRICS_PATH.exists():
        stored = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        default_threshold = float(stored.get("threshold", default_threshold))
    threshold = st.slider(
        "Alert above probability",
        min_value=0.05,
        max_value=0.95,
        value=default_threshold,
        step=0.01,
        help="Default is the validation-chosen F1-maximising threshold.",
    )
    st.caption(
        "The default threshold favours recall: it flags 95% of faulty validation "
        "readings but also 82% of healthy ones."
    )

if not MODEL_PATH.exists():
    st.error(
        f"Model not found at `{MODEL_PATH.relative_to(ROOT)}`. "
        "Run `python scripts/tune_engine_models.py` first."
    )
    st.stop()

model = joblib.load(MODEL_PATH)

c1, c2, c3 = st.columns(3)
with c1:
    rpm = st.number_input("Engine rpm", min_value=0, max_value=5000, value=746, step=1)
    oil_pressure = st.number_input(
        "Lub oil pressure (bar)", min_value=0.0, max_value=25.0, value=3.16, step=0.01
    )
with c2:
    fuel_pressure = st.number_input(
        "Fuel pressure (bar)", min_value=0.0, max_value=50.0, value=6.20, step=0.01
    )
    coolant_pressure = st.number_input(
        "Coolant pressure (bar)", min_value=0.0, max_value=25.0, value=2.17, step=0.01
    )
with c3:
    oil_temp = st.number_input(
        "Lub oil temperature (°C)", min_value=0.0, max_value=200.0, value=76.82, step=0.01
    )
    coolant_temp = st.number_input(
        "Coolant temperature (°C)", min_value=0.0, max_value=250.0, value=78.35, step=0.01
    )

# The single-row DataFrame required by the rubric.
reading = pd.DataFrame(
    [
        {
            "Engine rpm": rpm,
            "Lub oil pressure": oil_pressure,
            "Fuel pressure": fuel_pressure,
            "Coolant pressure": coolant_pressure,
            "lub oil temp": oil_temp,
            "Coolant temp": coolant_temp,
        }
    ]
)

st.subheader("Input reading")
st.dataframe(reading, use_container_width=True)

# Feature engineering is identical to training; no target is available at inference.
X = add_engine_features(reading)[FEATURES]
probability = float(model.predict_proba(X)[0, 1])
predicted = int(probability >= threshold)

st.subheader("Prediction")
col_a, col_b, col_c = st.columns(3)
col_a.metric("Condition", TARGET_LABELS[predicted])
col_b.metric("Faulty probability", f"{probability:.3f}")
col_c.metric("Threshold", f"{threshold:.2f}")

if predicted == 1:
    st.warning(
        "**Action:** schedule an inspection of oil pressure, fuel pressure and "
        "coolant temperature. A single reading is not proof of a fault — confirm "
        "with a second reading and the maintenance history.",
        icon="⚠️",
    )
else:
    st.success(
        "**Action:** no immediate inspection indicated. Continue routine "
        "monitoring; low RPM and rising fuel pressure remain risk markers.",
        icon="✅",
    )

with st.expander("Features passed to the model"):
    st.dataframe(X[FEATURES].T.rename(columns={0: "Value"}), use_container_width=True)
    st.caption(
        f"Target: `{TARGET}` (1 = faulty, 0 = healthy). "
        f"The model uses {len(FEATURES)} features: six sensors plus four ratios."
    )

st.caption(
    "Model: tuned Gradient Boosting · validation ROC-AUC 0.698 · PR-AUC 0.795 · "
    "Brier 0.207. The frozen test split is reserved for the final report."
)
