# MotorWatch — Predictive Maintenance Capstone

A reproducible predictive-maintenance pipeline built around the capstone's
official engine sensor dataset, with the earlier AI4I work retained as a
prototype/benchmark.

**Status:** Interim submission rebuilt on the official `engine_data.csv`
(19,535 readings, binary `Engine Condition`). The AI4I pipeline, simulator and
final-test results below are from the earlier prototype and are **not** part of
the official interim submission.
**Dataset:** `data/engine_data.csv` — six engine sensors, 63.05% faulty readings.
**Interim model:** tuned Gradient Boosting, validation ROC-AUC 0.6982, saved to
`models/engine_best.joblib`. The test split is still frozen.
**Deployment:** Streamlit Community Cloud is required by the final rubric;
Codespaces is only a development/demo environment (see `docs/CODESPACES.md`).

> **Not for safety-critical or autonomous use.** This is a teaching/demo project.

---

## Interim submission (data → experimentation tracking)

The interim deliverable covers data registration, EDA, data preparation and a
tuned, MLflow-tracked model. It does **not** score the frozen test split.

```bash
.venv/bin/python scripts/register_engine_data.py  # validate data/engine_data.csv
.venv/bin/python scripts/engine_eda.py             # Figures 1–5 + summary
.venv/bin/python scripts/prepare_engine_data.py    # clean + stratified 70/15/15 splits
.venv/bin/python scripts/tune_engine_models.py     # grid search + MLflow + saved model
.venv/bin/python scripts/build_interim_notebook.py # execute notebook, export HTML
.venv/bin/python scripts/build_report_pdf.py \
  --source docs/INTERIM_REPORT_CONCISE.md \
  --pdf docs/Rajeesh_Vengilatt_MotorWatch_InterimReport.pdf
.venv/bin/python scripts/build_report_docx.py \
  --source docs/INTERIM_REPORT_CONCISE.md \
  --docx docs/Rajeesh_Vengilatt_MotorWatch_InterimReport.docx
```

| Deliverable | Path |
|---|---|
| Interim report (PDF, submits) | `docs/Rajeesh_Vengilatt_MotorWatch_InterimReport.pdf` |
| Interim report (editable Word) | `docs/Rajeesh_Vengilatt_MotorWatch_InterimReport.docx` |
| Executed notebook (HTML, submits) | `notebooks/Rajeesh_Vengilatt_MotorWatch_Notebook.html` |
| Notebook source (runs in Colab) | `notebooks/Rajeesh_Vengilatt_MotorWatch_Notebook.ipynb` |
| Report source | `docs/INTERIM_REPORT_CONCISE.md` |
| Tuning results | `reports/engine_metrics.json` |
| Registration record | `reports/engine_data_registration.json` |
| EDA summary | `reports/engine_eda_summary.json` |
| Tuned model | `models/engine_best.joblib` |

CI (`.github/workflows/ci.yml`) runs registration, EDA and preparation in the
`data` job, uploads `data/processed/engine/` as the `motorwatch-engine-splits`
artifact, and the `model` job downloads it before tuning.

> Generated deliverables (`docs/*.pdf`, `docs/*.html`, `docs/*.docx`,
> `notebooks/*.ipynb`, `notebooks/*.html`, `reports/`) and copied course
> references (`docs/course/`)
> are **gitignored**. They remain on disk and can be regenerated with the
> scripts above. The committed model artefacts are `models/engine_best.joblib`
> and `models/engine_build_info.json`.
>
> The notebook is self-locating: on Google Colab the first cell clones this
> public repository and installs `mlflow`, then *Runtime → Run all* reproduces
> every output. The `.ipynb` is the editable source; the HTML export is the
> submitted evidence.

> The earlier AI4I artefacts (`reports/data_registration.json`,
> `reports/tuning_results.json`, `models/detection_*.joblib`, simulator outputs)
> are retained for provenance but are not the official interim evidence.

**Codespaces:** `.devcontainer/devcontainer.json` provisions Python 3.12 and the
dependencies; see `docs/CODESPACES.md`. Codespaces is a demo/development
environment, not a replacement for a public hosting URL.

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

# 3. THE ONLY script that opens the frozen test split — run once, at final week
.venv/bin/python scripts/evaluate_final.py

# 4. Run the app
.venv/bin/streamlit run app.py

# 5. Inspect the MLflow runs (optional)
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db

# 6. Tests and lint
.venv/bin/pytest -q      # 48 tests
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
- `reports/final_metrics.json` (test results, latency, drift, gates, agent quality)
- `data/local/alerts.db` (alert transitions and audit trail, git-ignored)
- `mlflow.db` (local SQLite tracking store, git-ignored)

**The AI4I test split was evaluated once by `scripts/evaluate_final.py` at final
week. Do not re-run it during development.** The simulator has its own held-out
runs (`test-r01`, `test-r02`).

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

## Final results (Tier 1 — frozen AI4I test split)

| Metric | Value |
|---|---|
| PR-AUC / ROC-AUC | 0.9258 / 0.9800 |
| Precision / recall / F1 at threshold 0.658 | 1.000 / 0.784 / 0.879 |
| Recall at precision ≥ 0.60 | 0.902 |
| Brier / log-loss | 0.0055 / 0.0275 |
| Single-row scoring p95 | 90 ms |

Recall at the chosen threshold is **below** the 0.80 target set on validation and
is reported as a miss; tool-wear recall is weak (1/8). Detail:
[`docs/FINAL_REPORT_DRAFT.md`](docs/FINAL_REPORT_DRAFT.md) and
`reports/final_metrics.json`.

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
| [`docs/MIDWAY_REPORT_DRAFT.md`](docs/MIDWAY_REPORT_DRAFT.md) | Written midway-report draft with measured results (test set was frozen) |
| [`docs/ENGINE_FINAL_REPORT.md`](docs/ENGINE_FINAL_REPORT.md) | Final report source on official engine data |
| `docs/Raj_MotorWatch_FinalReport.pdf` | 34-page final report deliverable |
| [`docs/FINAL_REPORT_DRAFT.md`](docs/FINAL_REPORT_DRAFT.md) | Earlier AI4I draft (prototype, not submitted) |
| [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) | Full report outline and viva preparation |
| [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) | Decisions and open questions |
| [`docs/INTERIM_REPORT.md`](docs/INTERIM_REPORT.md) | Official interim report source (engine data) |
| [`docs/SUBMISSION_PLAN.md`](docs/SUBMISSION_PLAN.md) | Interim and final submission plan |
| [`docs/CODESPACES.md`](docs/CODESPACES.md) | Codespaces setup and its limits |
| [`docs/course/README.md`](docs/course/README.md) | Copied course brief, guidelines, deck and architecture references |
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

- **Weeks 1–3 (done)** — data pipeline, EDA, calibrated detector, SHAP, MLflow,
  ten-motor simulator, early-warning evaluation, midway report draft.
- **Week 4 (code done)** — alert policy, SQLite audit, role checks, dashboard
  panels; public deployment pending a hosting decision.
- **Week 5 (done at prototype level)** — drift PSI, gated retraining, evidence-only
  explanation layer with permission-gated LLM hook and template fallback.
- **Week 6 (done)** — final frozen test evaluation, latency/drift/agent checks,
  full-report draft and demo checklist.
- **Remaining** — final engine-data evaluation and Streamlit Predict page,
  `pipeline.yml` with commit-back, Streamlit Community Cloud URL, evidence pack,
  and the cover fields in the interim report (programme/cohort, repository URL).
- **GitHub finding** — the prior course repos use `michiganapp`; the authenticated
  `gh` account is `oneteamus` and has read-only access to `michiganapp`. A push
  requires the `michiganapp` credentials or approval to create under `oneteamus`.
