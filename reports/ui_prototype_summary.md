# Dashboard Prototype Summary — styled operations console

**Build date:** 22 Nov 2026 (Week 1.5)
**Command:** `.venv/bin/streamlit run app.py`
**Status:** UI prototype · data, alerts, agent text and charts are simulated
**Follow-up:** detection model, simulator and audit persistence arrive in Weeks 2–4

---

## 1. What is built

A styled Streamlit operations console that mirrors the original MotorWatch HTML
prototype: dark theme, attention banner, metric tiles, ten motor cards, sensor
trend charts, alert log, model card, drift/retraining panels, agent explanation
panel, audit trail and admin surface.

| Feature | Implementation |
|---|---|
| Theme (colours, fonts, radial gradients) | `assets/styles.css` + `.streamlit/config.toml` |
| Inter font (via Google Fonts) | `@import` in `assets/styles.css` |
| Header, mission banner, attention banner, panels, cards, pills, timeline, metric cards, tables, gauge | `src/ui/theme.py` + `assets/styles.css` |
| Interactive charts | `src/ui/charts.py` — Plotly `trend_chart`, `variable_chart`, `risk_gauge` |
| Simulated readings | `src/ui/mock_data.py` — deterministic risk/sensor model |
| Live replay loop | `st_autorefresh(1.6 s)` while playing; "Pause / Next / Reset" buttons |
| Motor drill-down | URL query param `?motor=M-03`, history table, trend + risk timeline |
| Export | CSV export of sensor history and audit trail |

## 2. Verification

- `ruff check .` — clean.
- `pytest -q` — 26 tests pass, including `tests/test_ui.py` (bands, injection,
  history columns, threshold events, compact/pill/table/timeline).
- `AppTest` run — 0 exceptions, 7 tabs, 5 plotly charts, 3 dataframes.
- Browser screenshots reviewed for every tab (Overview, Motor Analytics,
  Sensor Logs, Alerts & MLOps, Agent Activity, Audit Trail, Admin).
- Live interactions verified: fault injection into M-03 (banner shows 2 critical
  motors), motor card selection by query param, all buttons functional.

## 3. Honest labels

- Every reading shows "SIMULATED DEMO" in the header; the app footer states that
  values are simulated until Weeks 2–4.
- Demo thresholds: healthy < 40 · warning 40–74 · critical 75–94 · simulated
  failure at 95+ (configurable in `src/ui/mock_data.py`).
- Risk scores are placeholder formulas, not model probabilities.

## 4. Known fidelity limits vs the HTML prototype

- Exact pixel spacing, hover animations and custom DOM behaviour — Streamlit owns
  the layout; we approximate with CSS.
- "Full-screen factory wallboard" — possible later with a custom frontend.
- Heavy client-side interactions — Streamlit reruns on interaction; we use
  session state and `st_autorefresh`.

## 5. Follow-ups

Week 2: calibration, threshold selection, SHAP, MLflow, model card.
Week 3: ten-motor simulator, early-warning model, lead-time evaluation, midway report.
Week 4: persistence, role-based access, production deployment.
Week 5: LangGraph explanation layer, drift, gated retraining.
