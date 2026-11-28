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
| **Data Preparation** — load from repo `data/`, clean and remove unnecessary columns, train/test split saved locally, splits available to next job as artifact | 10 | **Partial** | `scripts/prepare_engine_data.py`; `data/processed/engine/{train,validation,test}.csv`; hash manifest; `.github/workflows/ci.yml` artifact `motorwatch-engine-splits`. No unnecessary columns existed; one implausible row removed. Workflow not yet run on GitHub |
| **Model Building and Tracking** — load splits from artifact, define model + parameters, tune, log all tuned parameters, evaluate, save best model for pipeline commit | 8 | **Partial** | `src/engine/train.py` grids; all 24 candidate parameter sets + CV scores + 3 grid definitions logged to MLflow run `8c55093cfce146ea95d28e90e209386b`; `reports/engine_metrics.json`; `models/engine_best.joblib`; `pipeline.yml` commit-back. Remote push pending |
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
| **Model Deployment** — Streamlit app loads committed model, inputs saved into DataFrame, dependencies file, deployed on Streamlit Community Cloud | 12 | **Partial** | `pages/1_Predict.py`, `requirements.txt`, `app.py` all implemented; **no Community Cloud URL** — blocked on GitHub owner/credentials |
| **Automated GitHub Actions Workflow** — `pipeline.yml`, all ML steps, push all files to GitHub, end-to-end automation, auto-push updates to main | 15 | **Partial** | `.github/workflows/pipeline.yml` has all steps and `contents: write` commit-back with `[skip ci]`; **repo not pushed, workflow never ran** |
| **Output Evaluation** — GitHub link + folder screenshot + executed workflow screenshot; app link + app screenshot | 8 | **Missing** | none captured; all depend on push and deployment |
| Actionable Insights and Recommendations | 4 | **Done** | final PDF §8 |
| Business Report Quality | 6 | **Done** | 12-page concise PDF, 5 numbered figures, 13 numbered tables, appendix code, model card and data dictionary |

**Final local score: 52/60. 35 points (deployment 12 + workflow 15 + output 8) cannot be confirmed until the repo is pushed and the app deployed.**

---

## 3. Gaps fixed in this audit pass

1. **All tuned parameters were not logged.** Only the selected model's best parameters were in MLflow. Now all 24 candidate parameter sets, their CV scores and all three grid definitions are logged (verified: 52 params, 24 candidate sets, 24 CV metrics).
2. **Rubric headings were implicit.** Concise PDFs now have explicit §3.1–3.6 (collection/background, overview, univariate, bivariate, multivariate, insights) and an explicit "no unnecessary column to drop" statement in data preparation.
3. **Analysis trail was not obvious.** Added an Analysis Evidence Index to both concise PDFs (Appendix D / E) mapping each report section to the notebook section and machine record.
4. **Final report checklist gaps.** Added a compact data dictionary and model card to the concise final PDF while staying within 12 pages.

---

## 4. Remaining blockers (need user action)

| # | Blocker | Consequence |
|---|---|---|
| B1 | Repo `https://github.com/michiganapp/motorwatch.git` exists (public, empty), but the authenticated `oneteamus` account has `pull: true, push: false`. Need `oneteamus` added as a collaborator with **Write** access, or a `michiganapp` token with `repo` scope | Cannot push; workflow and deployment blocked; 35 final points at risk |
| B2 | Programme/cohort and repository URL placeholders on report covers | Report quality deduction |
| B3 | Exact interim/final deadlines unconfirmed | Schedule risk |
| B4 | Streamlit Community Cloud app not deployed | Deployment and output-evaluation points at risk |

**Command to unblock B1:** in GitHub, open `michiganapp/motorwatch` → **Settings → Collaborators → Add people** → add `oneteamus` with **Write** permission. Then I push `main`, trigger `pipeline.yml`, deploy to Streamlit Community Cloud and capture the four evidence screenshots. Alternatively provide a `michiganapp` PAT with `repo` scope.
