# MotorWatch — Predictive Maintenance Capstone

A reproducible, reviewer-facing predictive-maintenance proof of concept for a
ten-motor assembly line.

**Status:** Week 1 complete — data pipeline, EDA and detection baselines.
**Dataset:** AI4I 2020 (real, tabular, 10,000 readings, 3.39% failures).
**Early warning:** will be demonstrated on a documented ten-motor replay simulator
because AI4I has no timestamps. See the evidence tiers below.

> **Not for safety-critical or autonomous use.** This is a teaching/demo project.

---

## Quick start

```bash
# 1. Create the environment (Python 3.12)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Build data, splits, EDA figures and baseline models
.venv/bin/python scripts/build_all.py

# 3. Run the app
.venv/bin/streamlit run app.py

# 4. Tests and lint
.venv/bin/pytest -q
.venv/bin/ruff check .
```

The build writes:

- `data/processed/{train,validation,test}.csv` + `split_manifest.json`
- `reports/eda_summary.json`, `reports/metrics.json`
- `reports/figures/*.png`
- `models/detection_baseline.joblib`, `models/model_card.json`

The test split is created but **not used** until final evaluation.

### Dashboard prototype

`app.py` is a styled Streamlit operations console that follows the original
MotorWatch HTML design: dark theme, attention banner, metric tiles, ten motor
cards, sensor trend charts, alert log, model card, drift/retraining panels,
agent explanation panel, audit trail and admin surface.

```bash
.venv/bin/streamlit run app.py
```

The UI uses `assets/styles.css` for the theme, `src/ui/charts.py` for Plotly
figures and `src/ui/mock_data.py` for deterministic simulated readings. Every
value on the dashboard is labelled **simulated** until the Week 3 simulator and
Week 4 model integration are connected.

---

## Week 1 results (validation, not test)

| Model | CV PR-AUC | Validation PR-AUC | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|
| Dummy (prior) | 0.034 | 0.034 | 0.000 | 0.000 | 0.000 | 0.033 |
| Logistic Regression | 0.476 | 0.356 | 0.170 | 0.784 | 0.279 | 0.105 |
| **Random Forest (selected)** | **0.880 ± 0.046** | **0.881** | **0.927** | **0.745** | **0.826** | **0.010** |
| HistGradientBoosting | 0.872 ± 0.044 | 0.924 | 0.880 | 0.863 | 0.871 | 0.009 |

Selected by highest CV PR-AUC, preferring the simpler model when within 0.005.
The 0.5 threshold gives high precision but recall below the 0.80 target; Week 2
will calibrate the model and choose a cost-sensitive threshold on validation.

**Dataset:** 10,000 rows · 339 failures (3.39%) · 0 missing · 5 failure modes.
**Limitations:** AI4I has no timestamp; all Product IDs are unique; labels are
generated from deterministic rules on the same sensors.

---

## Evidence tiers

| Tier | What it supports | Status |
|---|---|---|
| **1 — real data** | Failure detection/classification on AI4I | Built |
| **2 — simulation** | Early warning, lead time, false alerts | Week 3 |
| **3 — optional real run-to-failure** | Genuine predictive lead time (NASA IMS/Paderborn) | Stretch |

Every claim in the reports names its tier. No "validated early warning" claim will
be made from AI4I.

---

## Project structure

```text
motorwatch/
├── app.py                  # Streamlit operations console (dashboard prototype)
├── pages/                  # Operations pages (Weeks 4–5)
├── assets/                 # Dashboard CSS + static assets
├── src/
│   ├── config.py           # paths, seeds, thresholds, feature lists
│   ├── data/               # load, validate, split
│   ├── features/           # derived detection features
│   ├── models/             # baseline training + evaluation
│   ├── ui/                 # theme, charts, mock data (dashboard prototype)
│   ├── simulation/         # ten-motor replay (Week 3)
│   ├── alerts/             # policy + outbox (Week 5)
│   ├── agents/             # LangGraph explanation layer (Week 5)
│   ├── monitoring/         # drift + metrics (Week 5)
│   └── auth/               # roles + audit (Week 4)
├── scripts/
│   ├── build_all.py        # one-command build
│   └── eda.py              # EDA figures + summary
├── tests/                  # validation, leakage, split, metrics tests
├── data/raw/               # AI4I CSV + attribution
├── models/                 # model artifact + model card
├── reports/                # metrics, EDA summary, figures, claims register
├── docs/                   # spec, plan, report outlines, decision log
└── .github/workflows/ci.yml
```

---

## Documentation

| File | Purpose |
|---|---|
| [`docs/SPEC.md`](docs/SPEC.md) | Full specification: data, ML, simulator, dashboard, agents, MLOps, requirements, tests, risks |
| [`docs/PLAN.md`](docs/PLAN.md) | Six-week plan, milestones, report schedule, demo plan |
| [`docs/MIDWAY_REPORT.md`](docs/MIDWAY_REPORT.md) | Midway report outline and submission pack |
| [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) | Full report outline and viva preparation |
| [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) | Decisions and open questions |
| [`docs/REVIEW.md`](docs/REVIEW.md) | Review of the original `spec-details` artifacts |
| [`reports/claims.md`](reports/claims.md) | Claim → evidence → tier register |

A copy of these documents is also in
`.../Dr/capstone/spec-details/report/`.

---

## Data attribution

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository,
CC BY 4.0. See [`data/raw/README.md`](data/raw/README.md).

> Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset.
> https://doi.org/10.24432/C5HS5C

---

## Roadmap

- **Week 2** — calibration, threshold selection, SHAP, MLflow, model card.
- **Week 3** — ten-motor simulator, early-warning model, lead-time evaluation,
  midway report.
- **Week 4** — operations dashboard and public deployment.
- **Week 5** — LangGraph agents, drift, gated retraining, hardening.
- **Week 6** — final evaluation, full report, demo.
