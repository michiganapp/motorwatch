# MotorWatch — Predictive Maintenance Capstone

A reproducible, reviewer-facing predictive-maintenance proof of concept for a
ten-motor assembly line.

**Status:** Week 3 complete — calibrated detection model (Tier 1) and a documented
ten-motor simulator with an early-warning model and lead-time evaluation (Tier 2).
**Dataset:** AI4I 2020 (real, tabular, 10,000 readings, 3.39% failures).
**Early warning:** demonstrated on a documented ten-motor replay simulator because
AI4I has no timestamps. These results are labelled Tier 2 everywhere.

> **Not for safety-critical or autonomous use.** This is a teaching/demo project.

---

## Quick start

```bash
# 1. Create the environment (Python 3.12)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Build data, splits, EDA figures, calibrated model and simulator
.venv/bin/python scripts/build_all.py
# Tier 1 only (faster; skips the simulator stage)
.venv/bin/python scripts/build_all.py --skip-sim

# 3. Run the app
.venv/bin/streamlit run app.py

# 4. Inspect the MLflow runs (optional)
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db

# 5. Tests and lint
.venv/bin/pytest -q
.venv/bin/ruff check .
```

The build writes:

- `data/processed/{train,validation,test}.csv` + `split_manifest.json`
- `reports/eda_summary.json`, `reports/metrics.json`
- `reports/figures/*.png` (EDA, PR/calibration, confusion matrix, SHAP, threshold)
- `models/detection_calibrated.joblib` (calibrated HGB; the Week 1 uncalibrated
  Random Forest is kept unchanged at `models/detection_baseline.joblib`)
- `models/model_card.json` (data hash, git SHA, thresholds, limitations)
- `data/processed/simulated_{readings,events}.parquet` (320k synthetic readings)
- `reports/simulation_metrics.json`, `reports/figures/14–16_*.png`
- `models/early_warning.joblib`, `models/early_warning_card.json`
- `mlflow.db` (local SQLite tracking store, git-ignored)

The AI4I test split is created but **not used** until final evaluation. The
simulator has its own held-out runs (`test-r01`, `test-r02`).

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

## Week 2 results (validation, not test)

**Selected:** HistGradientBoosting + isotonic calibration.
**Operating point:** threshold 0.658, target recall 0.80.

| Model | PR-AUC | Brier | Log-loss |
|---|---|---|---|
| Random Forest | 0.881 | 0.0097 | 0.0441 |
| Random Forest + sigmoid | 0.878 | 0.0091 | 0.0398 |
| Random Forest + isotonic | 0.856 | 0.0091 | 0.0504 |
| HistGradientBoosting | 0.924 | 0.0070 | 0.0329 |
| HistGradientBoosting + sigmoid | 0.922 | 0.0058 | 0.0291 |
| **HistGradientBoosting + isotonic (selected)** | **0.925** | **0.0054** | **0.0260** |

At the selected threshold (validation): **precision 1.000 · recall 0.863 ·
F1 0.926 · ROC-AUC 0.990**, with 0 false positives and 7 false negatives.
The critical band is 0.992 (high-precision, low-recall by design).

Selection: highest validation PR-AUC, then lower Brier, then simpler model.
Calibration method and thresholds are chosen on validation; the test split is
still frozen. SHAP top features: tool wear, rotational speed, temperature
difference, torque.

**Dataset:** 10,000 rows · 339 failures (3.39%) · 0 missing · 5 failure modes.
**Limitations:** AI4I has no timestamp; all Product IDs are unique; labels are
generated from deterministic rules on the same sensors; calibration is validated
on only 51 positive readings.

---

## Week 3 results (Tier 2 — simulated campaigns, not AI4I)

Ten motors × 16 runs × 2,000 five-minute ticks; 320,000 readings and 672
rule-defined failures. Runs are split 12/2/2 into train/validation/test.

| Metric (held-out simulated runs) | Early warning | Instantaneous detector |
|---|---|---|
| Failures detected inside the 1-hour window | 81 / 83 (97.6%) | 45 / 83 (54.2%) |
| Median lead time | 60 min | 15 min |
| Share with ≥ 30 min lead | 93.8% | 42.2% |
| False alerts per motor-hour | 0.0085 | 0.0165 |
| Row-level PR-AUC | 0.921 | 0.254 |

The warning model uses 33 trailing-window features and a validation threshold of
0.923 for recall ≥ 0.80. Failures happen when the documented AI4I rule is
crossed; degradation onset is known. Lead time is capped by the one-hour
horizon. The detector baseline is zero-shot (trained on AI4I, not the simulator).

**This is Tier 2 evidence.** It validates the measurement protocol, not field
performance. Full detail: [`reports/week3_summary.md`](reports/week3_summary.md).

---

## Evidence tiers

| Tier | What it supports | Status |
|---|---|---|
| **1 — real data** | Failure detection/classification on AI4I | Built |
| **2 — simulation** | Early warning, lead time, false alerts | Built (Tier 2 evidence) |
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
│   ├── models/             # registry, calibration, SHAP, training
│   ├── ui/                 # theme, charts, mock data (dashboard prototype)
│   ├── simulation/         # ten-motor replay (Week 3)
│   ├── alerts/             # policy + outbox (Week 5)
│   ├── agents/             # LangGraph explanation layer (Week 5)
│   ├── monitoring/         # drift + metrics (Week 5)
│   └── auth/               # roles + audit (Week 4)
├── scripts/
│   ├── build_all.py        # one-command build (includes simulator)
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
| [`docs/MIDWAY_REPORT_DRAFT.md`](docs/MIDWAY_REPORT_DRAFT.md) | Written midway-report draft with measured results (test set still frozen) |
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

- **Week 2 (done)** — calibration, threshold selection, SHAP, MLflow, model card.
- **Week 3 (done)** — ten-motor simulator, early-warning model, lead-time
  evaluation and a midway-report draft (title page and official template pending).
- **Week 4** — operations dashboard and public deployment.
- **Week 5** — LangGraph agents, drift, gated retraining, hardening.
- **Week 6** — final evaluation, full report, demo.
