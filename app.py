"""MotorWatch — interactive dashboard prototype.

The UI follows the original MotorWatch HTML prototype: dark operations console,
ten motor cards, attention banner, sensor trends, alerts, audit and MLOps panels.

All live tiles are **simulated** mock data.  The model panels read the real build
artifacts: the calibrated detector, SHAP explanations and the simulated
early-warning campaigns.  The banner, footer and captions say so.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st
from streamlit_autorefresh import st_autorefresh

from src.config import (
    FIGURES_DIR,
    FINAL_METRICS_PATH,
    METRICS_PATH,
    MODEL_CARD_PATH,
    SIM_METRICS_PATH,
)
from src.ui import mock_data as md
from src.ui.charts import risk_gauge, trend_chart, variable_chart
from src.ui.theme import (
    banner,
    header,
    html_block,
    inject_css,
    kv_grid,
    metric_cards,
    motor_grid,
    panel,
    section,
    table,
    timeline,
)

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="MotorWatch | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_css()

# The official rubric app: six sensor inputs → DataFrame → committed engine model.
st.page_link(
    "pages/1_Predict.py",
    label="Official predictor (engine sensor inputs)",
    icon="🔧",
)

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
DEFAULT_TICK = 12


def _init_state() -> None:
    st.session_state.setdefault("tick", DEFAULT_TICK)
    st.session_state.setdefault("scenario", "mixed")
    st.session_state.setdefault("running", False)
    st.session_state.setdefault("inject_tick", None)
    st.session_state.setdefault("users", md.users())


_init_state()


def _toggle_running() -> None:
    st.session_state.running = not st.session_state.running


def _step() -> None:
    st.session_state.tick = min(md.MAX_TICK, st.session_state.tick + 1)


def _reset() -> None:
    st.session_state.tick = DEFAULT_TICK
    st.session_state.inject_tick = None
    st.session_state.running = False


def _inject() -> None:
    st.session_state.inject_tick = st.session_state.tick


def _scenario_changed() -> None:
    st.session_state.tick = DEFAULT_TICK
    st.session_state.inject_tick = None
    st.session_state.running = False


def _selected_motor_id() -> str:
    raw = st.query_params.get("motor", "M-05")
    if isinstance(raw, list):
        raw = raw[0] if raw else "M-05"
    valid = {f"M-{i + 1:02d}" for i in range(10)}
    return raw if raw in valid else "M-05"


def _motor_index(motor_id: str) -> int:
    return int(motor_id.split("-")[1]) - 1


def _load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _load_model_card() -> dict | None:
    if not MODEL_CARD_PATH.exists():
        return None
    return json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))


def _load_sim_metrics() -> dict | None:
    if not SIM_METRICS_PATH.exists():
        return None
    return json.loads(SIM_METRICS_PATH.read_text(encoding="utf-8"))


def _load_final_metrics() -> dict | None:
    if not FINAL_METRICS_PATH.exists():
        return None
    return json.loads(FINAL_METRICS_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Live replay tick (mock)
# ---------------------------------------------------------------------------
if st.session_state.running:
    st_autorefresh(interval=1600, key="mw_autorefresh")
    st.session_state.tick = min(md.MAX_TICK, st.session_state.tick + 1)
    if st.session_state.tick >= md.MAX_TICK:
        st.session_state.running = False

tick = st.session_state.tick
scenario = st.session_state.scenario
inject_tick = st.session_state.inject_tick
selected_id = _selected_motor_id()
motors = md.build_motors(scenario, tick, inject_tick)
counts = {
    status: sum(1 for motor in motors if motor["status"] == status)
    for status in ("healthy", "warning", "critical")
}

header()

html_block(
    """
    <div class="mw-banner" style="border-left-color:#62d6ff">
      <div>
        <h3>Reviewer walkthrough</h3>
        <p>This is the styled UI prototype. Live tiles, alerts and agent text are
        simulated; the calibrated detector, SHAP explanations and the simulated
        early-warning campaign are live in “Alerts &amp; MLOps”; audit persistence
        and agents arrive in Weeks 5–6.</p>
      </div>
      <div class="mw-tag">Click any motor card to open its history</div>
    </div>
    """
)

(
    tab_overview,
    tab_motor,
    tab_logs,
    tab_mlops,
    tab_agents,
    tab_audit,
    tab_admin,
) = st.tabs(
    [
        "Factory Overview",
        "Motor Analytics",
        "Sensor Logs",
        "Alerts & MLOps",
        "Agent Activity",
        "Audit Trail",
        "Admin",
    ]
)


# ---------------------------------------------------------------------------
# Shared renderers
# ---------------------------------------------------------------------------
def render_motor_detail(motor_id: str, window: int = 40, key_prefix: str = "overview") -> None:
    index = _motor_index(motor_id)
    motor = md.motor_at(index, scenario, tick, inject_tick)
    history = md.history_frame(index, scenario, tick, inject_tick, window=window)
    events = md.threshold_events(history)

    section(
        f"{motor_id} · motor analytics",
        f"Type {motor['type']} · simulated replay · reading {tick}",
    )

    left, right = st.columns([2.15, 1], gap="large")
    with left:
        st.plotly_chart(
            trend_chart(history, motor_id),
            width="stretch",
            key=f"{key_prefix}_trend",
        )
        panel(
            "<h3 style='margin:0 0 8px;font-size:15px'>Assessment</h3>"
            f"<p class='mw-note'>Simulated risk <b>{motor['risk']}/100</b> · "
            f"status <b>{motor['status'].upper()}</b>. The strongest measured signals are "
            "torque, mechanical power and tool wear. This is a demo threshold, not a "
            "calibrated model probability.</p>"
            + timeline(events, tick)
        )
    with right:
        st.plotly_chart(
            risk_gauge(motor["risk"], motor["status"]),
            width="stretch",
            key=f"{key_prefix}_gauge",
        )
        panel(
            kv_grid(
                [
                    ("Risk score", f"{motor['risk']} / 100"),
                    ("Temperature", f"{motor['temp']:.1f} °C"),
                    ("Speed", f"{motor['rpm']:,} RPM"),
                    ("Torque", f"{motor['torque']:.1f} Nm"),
                    ("Tool wear", f"{motor['wear']:.0f} min"),
                    ("Machine type", motor["type"]),
                ]
            )
        )

    with st.expander("Recent readings", expanded=False):
        st.dataframe(
            history.tail(12).iloc[::-1],
            width="stretch",
            hide_index=True,
            key=f"{key_prefix}_history",
        )
    st.caption(
        "Simulation only. Ground-truth onset/failure timestamps are kept outside the "
        "scorer in the real pipeline; the lead time shown is not validated field performance."
    )


def render_controls() -> None:
    c1, c2, c3, c4, c5 = st.columns([1.1, 1.1, 1.1, 1.5, 1.3], gap="small")
    with c1:
        st.button(
            "⏸ Pause" if st.session_state.running else "▶ Resume",
            on_click=_toggle_running,
            width="stretch",
        )
    with c2:
        st.button("↻ Next reading", on_click=_step, width="stretch")
    with c3:
        st.button("Reset demo", on_click=_reset, width="stretch")
    with c4:
        st.selectbox(
            "Scenario",
            md.SCENARIOS,
            key="scenario",
            on_change=_scenario_changed,
        )
    with c5:
        st.button("⚡ Inject fault into M-03", on_click=_inject, width="stretch")


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
with tab_overview:
    banner(counts["critical"], counts["warning"], counts["healthy"], tick)

    metric_cards(
        [
            {"label": "Monitored motors", "value": "10", "hint": "Ten virtual motors"},
            {
                "label": "Healthy",
                "value": counts["healthy"],
                "hint": "risk < 40",
                "tone": "green",
            },
            {
                "label": "Warning",
                "value": counts["warning"],
                "hint": "risk 40–74",
                "tone": "amber",
            },
            {
                "label": "Critical",
                "value": counts["critical"],
                "hint": "risk 75+ · simulated failure at 95+",
                "tone": "red",
            },
        ]
    )

    render_controls()

    section("Motor fleet", "Select a card to inspect its sensor history")
    motor_grid(motors, selected_id)

    if selected_id:
        render_motor_detail(selected_id)

    st.markdown(
        "<p class='mw-note'>Demo thresholds: healthy &lt; 40 · warning 40–74 · "
        "critical 75–94 · simulated failure at 95+. Risk scores are illustrative "
        "placeholders until the calibrated model is connected.</p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Motor analytics
# ---------------------------------------------------------------------------
with tab_motor:
    options = [f"M-{i + 1:02d}" for i in range(10)]
    default_index = options.index(selected_id) if selected_id in options else 4
    choice = st.selectbox("Select motor", options, index=default_index, key="analytics_motor")
    render_motor_detail(choice, window=40, key_prefix="analytics")


# ---------------------------------------------------------------------------
# Sensor logs
# ---------------------------------------------------------------------------
with tab_logs:
    section("Sensor logs & charts", "Simulated sampling · one reading per motor per tick")
    left, right = st.columns([1, 1])
    with left:
        log_motor = st.selectbox(
            "Motor", [f"M-{i + 1:02d}" for i in range(10)], index=4, key="log_motor"
        )
    with right:
        variable_label = st.selectbox(
            "Variable",
            ["Temperature (°C)", "Speed (RPM)", "Torque (Nm)", "Tool wear (min)", "Risk / 100"],
            key="log_variable",
        )

    variable_map = {
        "Temperature (°C)": ("temperature_c", "Temperature °C"),
        "Speed (RPM)": ("rpm", "Speed RPM"),
        "Torque (Nm)": ("torque_nm", "Torque Nm"),
        "Tool wear (min)": ("tool_wear_min", "Tool wear min"),
        "Risk / 100": ("risk", "Risk / 100"),
    }
    column, label = variable_map[variable_label]
    log_history = md.history_frame(
        _motor_index(log_motor), scenario, tick, inject_tick, window=60
    )
    st.plotly_chart(
        variable_chart(log_history, column, label, log_motor),
        width="stretch",
        key=f"log_chart_{log_motor}_{column}",
    )

    st.dataframe(
        log_history.tail(20).iloc[::-1],
        width="stretch",
        hide_index=True,
        key="log_table",
    )
    st.download_button(
        "↓ Export sensor history CSV",
        data=log_history.to_csv(index=False),
        file_name=f"motorwatch_{log_motor}_sensor_history.csv",
        mime="text/csv",
    )
    st.caption(
        "Each row records the timestamp, motor, all sensor variables and the simulated "
        "risk score. Values are generated, not hardware readings."
    )


# ---------------------------------------------------------------------------
# Alerts & MLOps
# ---------------------------------------------------------------------------
with tab_mlops:
    section("Alert log", "Simulated alerts · acknowledgement and audit in Week 4")
    alert_rows = md.alerts_from_motors(motors, tick)
    st.markdown(
        table(
            ["Reading", "Motor", "Severity", "Message", "Status"],
            alert_rows,
            empty="No active alerts at this reading.",
        ),
        unsafe_allow_html=True,
    )

    section("Model card & held-out metrics", "Week 2 calibrated · validation only")
    metrics = _load_metrics()
    if metrics:
        selected = metrics["selected_model"]
        short_name = selected.replace("HistGradientBoosting", "HGB").replace("Random Forest", "RF")
        validation = metrics.get("validation_at_threshold") or metrics["validation"][selected]
        threshold = metrics.get("decision_threshold", 0.5)
        method = metrics.get("calibration", {}).get("method", "uncalibrated")
        critical = metrics.get("operating_point", {}).get("critical_threshold")
        metric_cards(
            [
                {
                    "label": "Selected model",
                    "value": short_name,
                    "hint": f"{method} calibration",
                },
                {
                    "label": "Validation PR-AUC",
                    "value": f"{validation['pr_auc']:.3f}",
                    "hint": "held-out validation",
                    "tone": "green",
                },
                {
                    "label": "Precision / recall",
                    "value": f"{validation['precision']:.2f} / {validation['recall']:.2f}",
                    "hint": f"threshold {threshold:.2f}",
                },
                {
                    "label": "Brier",
                    "value": f"{validation['brier']:.3f}",
                    "hint": "calibrated · lower is better",
                },
            ]
        )
        if critical is not None:
            st.caption(
                f"Alert threshold {threshold:.3f} (target recall "
                f"{metrics['operating_point']['target_recall']:.0%}) · "
                f"critical band {critical:.3f}. Test split still frozen."
            )

        left, right = st.columns([1, 1], gap="large")
        with left:
            pr_path = FIGURES_DIR / "06_pr_curve_validation.png"
            if pr_path.exists():
                st.image(str(pr_path), caption="Precision–recall curve (validation)")
        with right:
            cal_path = FIGURES_DIR / "10_calibration_validation.png"
            if cal_path.exists():
                st.image(str(cal_path), caption="Reliability diagram (validation)")

        left, right = st.columns([1, 1], gap="large")
        with left:
            shap_path = FIGURES_DIR / "11_shap_summary.png"
            if shap_path.exists():
                st.image(str(shap_path), caption="SHAP global importance (validation)")
        with right:
            fi_path = FIGURES_DIR / "08_feature_importance.png"
            if fi_path.exists():
                st.image(str(fi_path), caption="Feature importance (selected model)")

        left, right = st.columns([1, 1], gap="large")
        with left:
            local_path = FIGURES_DIR / "12_shap_local_example.png"
            if local_path.exists():
                st.image(str(local_path), caption="Local SHAP explanation (highest-risk reading)")
        with right:
            thr_path = FIGURES_DIR / "13_threshold_tradeoff.png"
            if thr_path.exists():
                st.image(str(thr_path), caption="Threshold trade-off (validation)")

        card = _load_model_card()
        with st.expander("View model card JSON", expanded=False):
            st.json(card or {"note": "Run scripts/build_all.py to generate the model card."})
    else:
        st.info("Run `python scripts/build_all.py` to generate the metrics.")

    section("Early warning · simulated campaigns", "Tier 2 evidence · held-out simulated runs")
    sim = _load_sim_metrics()
    if sim:
        warning = sim["warning_model"]
        events = warning["events"]
        detector = sim["baseline_detector"]["events"]
        metric_cards(
            [
                {
                    "label": "Failures detected",
                    "value": f"{events['detected']}/{events['events']}",
                    "hint": "within the 1-hour window",
                    "tone": "green",
                },
                {
                    "label": "Median lead time",
                    "value": f"{events['lead_median_minutes']:.0f} min",
                    "hint": "inside the 1-hour window",
                },
                {
                    "label": "False alerts",
                    "value": f"{events['false_alerts_per_motor_hour']:.3f}/h",
                    "hint": "per motor-hour",
                },
                {
                    "label": "Detector baseline",
                    "value": f"{detector['detected']}/{detector['events']}",
                    "hint": f"median {detector['lead_median_minutes']:.0f} min",
                },
            ]
        )
        st.caption(
            f"Scores come from {sim['simulator']['motor_count']} simulated motors × "
            f"{sim['simulator']['ticks_per_run']} ticks at "
            f"{sim['simulator']['step_minutes']}-minute steps "
            f"({events['motor_hours']:,.0f} motor-hours). Generator-defined failures; "
            "not field evidence."
        )
        left, right = st.columns([1, 1], gap="large")
        with left:
            trace_path = FIGURES_DIR / "14_simulation_health_trace.png"
            if trace_path.exists():
                st.image(str(trace_path), caption="Warning before a simulated failure")
        with right:
            lead_path = FIGURES_DIR / "15_lead_time_comparison.png"
            if lead_path.exists():
                st.image(str(lead_path), caption="Lead time vs the instantaneous detector")
        with st.expander("View simulation metrics JSON", expanded=False):
            st.json(sim)
    else:
        st.info("Run `python scripts/build_all.py` to generate the simulation metrics.")

    section("Final held-out evaluation", "AI4I test split · evaluated once · Tier 1")
    final = _load_final_metrics()
    if final:
        detection = final["detection"]
        cm = detection["confusion_matrix"]
        metric_cards(
            [
                {
                    "label": "Test PR-AUC",
                    "value": f"{detection['pr_auc']:.3f}",
                    "hint": "frozen 1,500-row test split",
                    "tone": "green",
                },
                {
                    "label": "Precision / recall",
                    "value": f"{detection['precision']:.2f} / {detection['recall']:.2f}",
                    "hint": f"threshold {detection['threshold']:.3f}",
                },
                {
                    "label": "Recall @ P ≥ 0.60",
                    "value": f"{detection['recall_at_precision_0.60']:.2f}",
                    "hint": "cost-sensitive operating point",
                },
                {
                    "label": "Scoring p95",
                    "value": f"{final['engineering']['latency']['single_row_p95_ms']:.0f} ms",
                    "hint": "single-row latency",
                },
            ]
        )
        st.caption(
            f"Confusion: {cm['tn']} TN · {cm['fp']} FP · {cm['fn']} FN · {cm['tp']} TP. "
            "Recall at the chosen threshold is 0.78 on test (target 0.80 was set on "
            "validation); the lower-threshold operating point reaches "
            f"{detection['recall_at_precision_0.60']:.2f} at precision ≥ 0.60. "
            "Tool-wear failures remain the weakest mode."
        )
        with st.expander("View final metrics JSON", expanded=False):
            st.json(final)
    else:
        st.info("Run `python scripts/evaluate_final.py` to evaluate the frozen test split.")

    section("Drift monitoring", "PSI against the training reference · mock values")
    st.markdown(
        table(
            ["Feature", "PSI", "Status"],
            md.drift_rows(),
        ),
        unsafe_allow_html=True,
    )

    section("Controlled retraining", "Gated demo · never automatic")
    st.markdown(
        table(
            ["Metric", "Production", "Candidate", "Delta"],
            md.retrain_rows(),
        ),
        unsafe_allow_html=True,
    )
    c1, c2, _ = st.columns([1, 1, 2])
    with c1:
        st.button("Run comparison (Week 5)", disabled=True, width="stretch")
    with c2:
        st.button("Promote candidate (admin)", disabled=True, width="stretch")
    st.caption(
        "Promotion is blocked unless the candidate improves held-out metrics and an "
        "administrator confirms. This is a demonstration, not an automated pipeline."
    )


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------
with tab_agents:
    section(
        "Agent activity",
        "Explanation layer · deterministic policy decides · template fallback",
    )
    agent_motor_id = st.selectbox(
        "Explain motor",
        [f"M-{i + 1:02d}" for i in range(10)],
        index=_motor_index(selected_id),
        key="agent_motor",
    )
    agent_motor = md.motor_at(_motor_index(agent_motor_id), scenario, tick, inject_tick)
    output = md.agent_output(agent_motor)

    metric_cards(
        [
            {"label": "Motor", "value": output["motor_id"], "hint": f"status {output['status']}"},
            {"label": "Model score", "value": f"{output['score']}/100", "hint": "deterministic input"},
            {
                "label": "Agent latency",
                "value": f"{output['latency_ms']} ms",
                "hint": "template fallback",
            },
            {
                "label": "Delivery",
                "value": "Drafted",
                "hint": "human approval required",
            },
        ]
    )

    a, b, c = st.columns(3, gap="large")
    with a:
        panel(
            "<h3 style='margin:0 0 8px;font-size:15px'>1 · Fault analysis</h3>"
            f"<p class='mw-note'>{html.escape(output['analysis'])}</p>"
            "<p class='mw-note'><b>Uncertainty:</b> the model score is probabilistic; "
            "the explanation lists measured contributors, not a confirmed root cause.</p>"
        )
    with b:
        panel(
            "<h3 style='margin:0 0 8px;font-size:15px'>2 · Maintenance recommendation</h3>"
            f"<p class='mw-note'>{html.escape(output['recommendation'])}</p>"
            "<p class='mw-note'><b>Guardrail:</b> inspection guidance only; no autonomous "
            "maintenance commands.</p>"
        )
    with c:
        panel(
            "<h3 style='margin:0 0 8px;font-size:15px'>3 · Notification draft</h3>"
            f"<p class='mw-note'>{html.escape(output['draft'])}</p>"
            f"<p class='mw-note'><b>Policy:</b> {html.escape(output['policy'])}</p>"
        )

    section("Evidence used by the explanation", "Measured features only")
    evidence_rows = [
        [name, value, note] for name, value, note in output["evidence"]
    ]
    st.markdown(
        table(["Feature", "Value", "Observation"], evidence_rows),
        unsafe_allow_html=True,
    )
    st.caption(
        "The agent cannot change the score, severity, recipients or model version. "
        "The rule-based policy owns the alert decision."
    )


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------
with tab_audit:
    section("Activity audit trail", "Demo records · persisted audit in Week 4")
    audit = md.audit_rows()
    st.markdown(
        table(["Time", "Actor", "Role", "Action"], audit),
        unsafe_allow_html=True,
    )
    st.download_button(
        "↓ Export audit CSV",
        data="time,actor,role,action\n"
        + "\n".join(",".join(row) for row in audit),
        file_name="motorwatch_audit.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------
with tab_admin:
    section("User management", "Demo accounts · role enforcement arrives in Week 4")
    st.info(
        "The final app uses hashed passwords and server-side role checks. "
        "This prototype shows the admin surface only.",
        icon="🔐",
    )
    st.markdown(
        table(["User", "Role", "Status"], st.session_state.users),
        unsafe_allow_html=True,
    )

    with st.form("add_user", clear_on_submit=True):
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            new_name = st.text_input("Display name", placeholder="e.g. Shift Supervisor")
        with c2:
            new_role = st.selectbox("Role", ["viewer", "engineer", "manager", "admin"])
        with c3:
            st.write("")
            submitted = st.form_submit_button("Add demo user", width="stretch")
        if submitted:
            if new_name.strip():
                st.session_state.users.append([new_name.strip(), new_role, "Active"])
                st.success(f"Added {new_name.strip()} as {new_role}.")
            else:
                st.error("Enter a display name.")

    st.caption(
        "Demo only. Do not enter real credentials. Production authentication, password "
        "hashing and server-side permissions are out of scope for the prototype."
    )


html_block(
    "<p class='mw-note' style='margin-top:26px;border-top:1px solid #2b3d58;padding-top:14px'>"
    "MotorWatch proof of concept · simulated data · not for safety-critical or autonomous "
    "use · AI4I 2020 (CC BY 4.0) · model and simulator evidence is labelled by tier in the reports."
    "</p>"
)
