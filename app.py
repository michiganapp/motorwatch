"""MotorWatch — Streamlit entry point.

Week 1 shell: shows the dataset summary, baseline metrics and EDA figures.
The full operations dashboard (ten-motor replay, alerts, audit, MLOps) is built
in Weeks 4–5; this page is intentionally small and honest about its stage.
"""

from __future__ import annotations

import json

import streamlit as st

from src.config import FIGURES_DIR, METRICS_PATH

st.set_page_config(
    page_title="MotorWatch | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
)

st.title("⚙️ MotorWatch")
st.caption("Predictive maintenance capstone · Week 1 foundation")

st.warning(
    "**Demo / proof of concept.** AI4I is used for failure detection. "
    "Early warning will be demonstrated on a documented simulator because AI4I "
    "has no timestamps. Not for safety-critical or autonomous use.",
    icon="⚠️",
)

if not METRICS_PATH.exists():
    st.error(
        "No metrics found. Run `python scripts/build_all.py` to generate the "
        "dataset summary, splits and baseline results."
    )
    st.stop()

metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
dataset = metrics["dataset"]
selected = metrics["selected_model"]
validation = metrics["validation"][selected]

st.subheader("Week 1 snapshot")

cols = st.columns(4)
cols[0].metric("Readings", f"{dataset['rows']:,}")
cols[1].metric("Failures", f"{dataset['failure_count']:,}", f"{dataset['failure_rate']:.2%}")
cols[2].metric("Selected model", selected)
cols[3].metric("Validation PR-AUC", f"{validation['pr_auc']:.3f}")

cols = st.columns(4)
cols[0].metric("Precision", f"{validation['precision']:.3f}")
cols[1].metric("Recall", f"{validation['recall']:.3f}")
cols[2].metric("F1", f"{validation['f1']:.3f}")
cols[3].metric("Brier", f"{validation['brier']:.3f}")

st.info(
    "Validation only — the test split is frozen for final evaluation. "
    "Calibration and the final decision threshold are Week 2 work.",
    icon="🧪",
)

tab_data, tab_models, tab_figures, tab_next = st.tabs(
    ["Dataset", "Baseline models", "Figures", "What's next"]
)

with tab_data:
    st.markdown("### AI4I 2020 at a glance")
    left, right = st.columns(2)
    with left:
        st.write("**Machine types**")
        st.json(dataset["machine_type_counts"])
        st.write("**Failure modes**")
        st.json(dataset["failure_mode_counts"])
    with right:
        st.write("**Sensor ranges**")
        st.json(dataset["sensor_ranges"])
    st.write("**Known data limitations**")
    for note in dataset["notes"]:
        st.markdown(f"- {note}")

with tab_models:
    st.markdown("### Cross-validation (5-fold, training split)")
    rows = []
    for name, values in metrics["cv"].items():
        rows.append(
            {
                "Model": name,
                "PR-AUC": f"{values['pr_auc']['mean']:.3f} ± {values['pr_auc']['std']:.3f}",
                "ROC-AUC": f"{values['roc_auc']['mean']:.3f} ± {values['roc_auc']['std']:.3f}",
                "F1": f"{values['f1']['mean']:.3f} ± {values['f1']['std']:.3f}",
                "Brier": f"{values['brier']['mean']:.3f} ± {values['brier']['std']:.3f}",
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.markdown("### Validation metrics")
    rows = []
    for name, values in metrics["validation"].items():
        rows.append(
            {
                "Model": name,
                "PR-AUC": values["pr_auc"],
                "ROC-AUC": values["roc_auc"],
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1": values["f1"],
                "Brier": values["brier"],
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.caption(f"Selection rule: {metrics['selection_rule']}")

with tab_figures:
    st.markdown("### Exploratory and evaluation figures")
    figure_paths = sorted(FIGURES_DIR.glob("*.png"))
    if not figure_paths:
        st.info("No figures yet. Run `python scripts/build_all.py`.")
    for path in figure_paths:
        st.image(str(path), caption=path.name, use_container_width=True)

with tab_next:
    st.markdown(
        """
### Roadmap

- **Week 2** — calibration, threshold selection, SHAP, MLflow, model card.
- **Week 3** — ten-motor simulator, early-warning model, lead-time evaluation,
  midway report.
- **Week 4** — operations dashboard (overview, motor analytics, sensor logs,
  alerts, audit) and public deployment.
- **Week 5** — LangGraph explanation layer, drift, gated retraining, tests.
- **Week 6** — final evaluation, full report, demo.

### Honest claims

- **Tier 1 (real data):** failure detection on AI4I.
- **Tier 2 (simulation):** early warning, lead time and false alerts.
- **Tier 3 (optional):** real run-to-failure data, if time permits.
        """
    )
