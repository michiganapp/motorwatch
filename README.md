# MotorWatch — Predictive Maintenance Capstone

A reproducible predictive-maintenance pipeline built on the capstone's official
engine sensor dataset, submitted as the final PGP-AIML capstone project.

**Status:** Final submission. The frozen test split has been scored **once**;
its results are below and in `reports/engine_final_metrics.json`.
**Dataset:** `data/engine_data.csv` — 19,535 readings, six engine sensors, binary
`Engine Condition` (1 = faulty, 63.05% of readings).
**Model:** tuned Gradient Boosting (learning rate 0.03, depth 2, 300 trees),
validation ROC-AUC 0.6982, threshold 0.4262, saved to
`models/engine_best.joblib`.
**Tracking:** MLflow, SQLite store at `mlflow.db`.
**App:** https://motorwatch-4nfu79jnnwa3jtzdn8uv3h.streamlit.app

> **Not for safety-critical or autonomous use.** This is a teaching/demo project.

---

## Final results (frozen test split, n = 2,931)

| Metric | Value |
|---|---|
| ROC-AUC / PR-AUC | 0.6991 / 0.7979 |
| Accuracy / precision | 0.6575 / 0.6595 |
| Recall / F1 | 0.9443 / 0.7766 |
| Brier (raw / calibrated) | 0.2068 / 0.2073 |
| Confusion matrix | TN 182 · FP 901 · FN 103 · TP 1,745 |

The model is a high-recall triage aid, not an autonomous controller: it catches
94% of faults while flagging many healthy readings, so a human confirms every
alert. Metrics and figures are written by scripts, never typed by hand.

## Pipeline

`.github/workflows/pipeline.yml` runs on every push to `main` and on
`workflow_dispatch`:

1. `data` job — install, `ruff`, `pytest`, register the dataset, run EDA,
   prepare the stratified 70/15/15 splits, publish them as the
   `motorwatch-engine-splits` artifact.
2. `model` job — download that artifact, tune three ensembles with 3-fold CV,
   log every candidate to MLflow, evaluate on validation, upload the model and
   metrics as the `motorwatch-engine-model` artifact, then commit the refreshed
   model bundle back to `main` with `[skip ci]`.

## Reproduction

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python scripts/register_engine_data.py   # validate data/engine_data.csv
.venv/bin/python scripts/engine_eda.py             # Figures 1-5 + EDA summary
.venv/bin/python scripts/prepare_engine_data.py    # clean + stratified splits
.venv/bin/python scripts/tune_engine_models.py     # grid search + MLflow + model

# Opens the frozen test split. Run once; documented in the report.
.venv/bin/python scripts/evaluate_engine_final.py
.venv/bin/python scripts/build_final_figures.py

.venv/bin/python scripts/build_final_notebook.py   # execute + export HTML
.venv/bin/python scripts/build_final_report.py     # DOCX + PDF

.venv/bin/streamlit run app.py                     # operations console
.venv/bin/streamlit run pages/1_Predict.py         # official predictor
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Repository layout

| Path | Contents |
|---|---|
| `data/` | official `engine_data.csv` and raw copy |
| `src/engine/` | schema, data prep, features, training, evaluation |
| `scripts/` | registration, EDA, preparation, tuning, final evaluation, builders |
| `models/` | committed model bundle and build metadata |
| `pages/1_Predict.py` | Streamlit predictor (six sensor inputs → probability) |
| `app.py`, `src/ui/` | styled operations console (clearly labelled demo) |
| `docs/` | report sources, evidence screenshots, method notes |
| `.github/workflows/` | CI and the ML Pipeline |

## Submission artefacts

The two graded files are submitted separately:
`Rajeesh_Vengilatt_MotorWatch_FinalReport.pdf` and
`Rajeesh_Vengilatt_MotorWatch_Notebook.html` (executed end-to-end with no empty
outputs). Their sources — `docs/FINAL_REPORT_CONCISE.md` and the notebook builder
— are in this repository. Generated PDFs, DOCX, HTML and the `reports/` JSON are
gitignored to keep the history clean; the committed model artefacts are
`models/engine_best.joblib` and `models/engine_build_info.json`.

The notebook is self-locating: on Google Colab its first cell clones this public
repository and installs `mlflow`, so *Runtime → Run all* reproduces every output.
External data or pre-trained models are not used; every figure is generated from
the registered CSV.

## Historical prototype (not submitted)

The earlier AI4I and simulator work (`scripts/eda.py`, `scripts/train.py`,
`models/detection_*.joblib`, `reports/*_summary.md`) is retained for provenance.
It used a different dataset and protocol, is not part of the final evidence, and
its numbers must not be read as this project's results. The final submission uses
only the official engine dataset and the pipeline described above.

**Codespaces:** `.devcontainer/devcontainer.json` provisions Python 3.12 and the
dependencies; see `docs/CODESPACES.md`. Codespaces is a development environment,
not a replacement for the public Streamlit URL.
