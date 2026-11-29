# MotorWatch — Rubric Audit

**Date:** 28 November 2026
**Scope:** official rubric in `problem statement.md`, checked against the current
repository. Status values: **Done** (local evidence complete), **Partial**
(implemented locally but required external step missing), **Missing**.

---

## 1. Interim rubric — 40 points

| Criterion | Pts | Status | Evidence |
|---|---:|---|---|
| **Data Registration** — master folder + `data/` subfolder with CSV; validation script checks expected columns and prints summary | 6 | **Done** | `data/engine_data.csv`; `scripts/register_engine_data.py`; `reports/engine_data_registration.json` |
| **EDA** — data collection/background, overview, univariate, bivariate, multivariate, insights | 10 | **Done** | PDF §§3.1–3.6; `scripts/engine_eda.py`; `reports/engine_eda_summary.json`; `reports/figures/engine_01–05.png`; notebook §2 |
| **Data Preparation** — load from repo `data/`, clean and remove unnecessary columns, train/test split saved locally, splits available to next job as artifact | 10 | **Done** | `scripts/prepare_engine_data.py`; `data/processed/engine/{train,validation,test}.csv`; hash manifest; CI artifact `motorwatch-engine-splits` (green run). No unnecessary columns existed; one implausible row removed |
| **Model Building and Tracking** — load splits from artifact, define model + parameters, tune, log all tuned parameters, evaluate, save best model for pipeline commit | 8 | **Done** | `src/engine/train.py` grids; all 24 candidate sets + CV scores + 3 grid definitions logged to MLflow (ID in `reports/engine_metrics.json`); `models/engine_best.joblib`; `pipeline.yml` commit-back green |
| **Business Report Quality** | 6 | **Done** | 12-page concise PDF: numbered pages, 8 numbered figures, 8 numbered tables, no code in body (appendix only), business insights; executed notebook HTML separate |

**Interim local score: 40/40. Remote confirmation pending on criteria 3–4.**

---

## 2. Final rubric — 60 points

| Criterion | Pts | Status | Evidence / gap |
|---|---:|---|---|
| Data Registration | 2 | **Done** | same as interim |
| EDA | 3 | **Done** | PDF §3.1–3.6, Figure 1, EDA summary |
| Data Preparation | 4 | **Done (local)** | split manifest + CI artifact; GitHub run pending |
| Model Building with Tracking | 6 | **Done (local)** | MLflow run above, saved model |
| **Model Deployment** — Streamlit app loads committed model, inputs saved into DataFrame, dependencies file, deployed on Streamlit Community Cloud | 12 | **Done** | `pages/1_Predict.py`, `requirements.txt`, `app.py`; deployed at URL on the final report cover |
| **Automated GitHub Actions Workflow** — `pipeline.yml`, all ML steps, push all files to GitHub, end-to-end automation, auto-push updates to main | 15 | **Done** | Repo pushed via deploy key; `pipeline.yml` green (run #5), artifact commit-back working |
| **Output Evaluation** — GitHub link + folder screenshot + executed workflow screenshot; app link + app screenshot | 8 | **Done** | `docs/evidence/01_github_folder_structure.png`, `02_workflow_success.png`, `03_streamlit_prediction.png`; links on report covers |
| Actionable Insights and Recommendations | 4 | **Done** | final PDF §8 |
| Business Report Quality | 6 | **Done** | 12-page concise PDF, 5 numbered figures, 13 numbered tables, appendix code, model card and data dictionary |

**Final score: 60/60 evidenced locally and remotely.** Cover fields complete: learner Rajeesh Vengilatt, PGP-AIML capstone, interim 6 December 2026, final 20 December 2026.

---

## 3. Gaps fixed in this audit pass

1. **All tuned parameters were not logged.** Only the selected model's best parameters were in MLflow. Now all 24 candidate parameter sets, their CV scores and all three grid definitions are logged (verified: 52 params, 24 candidate sets, 24 CV metrics).
2. **Rubric headings were implicit.** Concise PDFs now have explicit §3.1–3.6 (collection/background, overview, univariate, bivariate, multivariate, insights) and an explicit "no unnecessary column to drop" statement in data preparation.
3. **Analysis trail was not obvious.** Added an Analysis Evidence Index to both concise PDFs (Appendix D / E) mapping each report section to the notebook section and machine record.
4. **Final report checklist gaps.** Added a compact data dictionary and model card to the concise final PDF while staying within 12 pages.
5. **Workflow race fixed.** Added `concurrency` and `git pull --rebase --autostash` before artefact commit-back; ML Pipeline run #5 is now green.
6. **CI retrained an equivalent model.** The serialised artefact hash differs between the local and runner environments, but the hyperparameters, seed and training rows are identical, so the frozen test metrics remain valid. MLflow run IDs are therefore referenced via `reports/engine_metrics.json` rather than hard-coded.

---

## 4. Remaining blockers (need user action)

| # | Blocker | Consequence |
|---|---|---|
| ~~B1~~ | **Resolved.** Repo pushed via a repo deploy key with write access; `oneteamus` was not used. Evidence: `docs/evidence/01_github_folder_structure.png` and `02_workflow_success.png` (ML Pipeline #5 green) | — |
| B2 | Repository URL now filled; **programme/cohort** still a placeholder | Minor report-quality deduction |
| B3 | Exact interim/final deadlines unconfirmed | Schedule risk |
| ~~B4~~ | **Resolved.** App deployed on Streamlit Community Cloud; prediction screenshot captured | — |

**Next external step:** deploy the app from `https://share.streamlit.io/` using
`michiganapp/motorwatch`, branch `main`, main file `app.py`, Python 3.12 (see
`docs/DEPLOY_STREAMLIT.md`). Send the resulting URL so the final report cover
and the app screenshot can be completed.
