# MotorWatch — Interim and Final Submission Plan

**Prepared:** 28 November 2026 · **Updated:** 28 November 2026 (interim rebuilt)
**Official sources:** `problem statement.md`, `interim/interim-report.md`,
`interim/Capstone Project 3 - Predictive Maintenance - Guidelines.pdf`,
`spec-details/streamlit_github_deployment_plan.md`.

---

## 0. Three facts that change the plan

1. **The official dataset is `engine_data.csv`, not AI4I.**
   The problem statement describes six engine sensors (RPM, lubricating-oil
   pressure, fuel pressure, coolant pressure, oil temperature, coolant
   temperature) and a binary `Engine Condition`. The file is 19,535 rows × 7
   columns, no missing values, 12,317 faulty (63.1%) and 7,218 healthy (36.9%).
   The current pipeline and the interim PDF are built on AI4I 2020, a different
   dataset with different sensors and a 3.39% failure rate. This is the largest
   submission risk.

2. **The final rubric requires Streamlit Community Cloud, not Hugging Face or
   Codespaces.**
   Deployment is worth 12 points and the output criterion (8 points) asks for a
   Streamlit app link plus a screenshot. Codespaces is a cloud IDE; its forwarded
   URL is temporary and access-controlled, so it cannot satisfy that criterion.
   Use Codespaces for development and the viva, and Streamlit Community Cloud
   for the submitted URL.

3. **GitHub Actions is the heaviest single criterion (15 points).**
   The rubric asks for a `pipeline.yml` that runs every ML step end to end and
   "automatically push[es] code updates to the main branch". That is a
   commit-back step, not just a test workflow. The current `ci.yml` runs lint,
   tests and a data→model artifact hand-off but does not commit anything back.

---

## 1. Decisions needed before work starts

| # | Decision | Options | Default if no answer |
|---|---|---|---|
| D1 | Primary dataset | (a) switch to `engine_data.csv`; (b) keep AI4I with written mentor approval | **(a) confirmed** — interim rebuilt on engine data |
| D2 | GitHub owner / visibility | `michiganapp` (prior course repos) or `oneteamus` (authenticated) | **blocked**: `oneteamus` has read-only access to `michiganapp`; need its credentials or approval to create under `oneteamus` |
| D3 | Interim status | already submitted / not yet submitted | **confirmed: not submitted** |
| D4 | Deadline dates | exact interim and final dates | interim this week; final week of 4 Jan 2027 (from `PLAN.md`) |
| D5 | Hosting | Streamlit Community Cloud (rubric) | **confirmed**: Streamlit Community Cloud; Codespaces only for development/viva |

**Recommendation:** switch the primary dataset to `engine_data.csv` now, keep
AI4I only as an appendix benchmark if time allows, publish a public repo, and
deploy on Streamlit Community Cloud.

---

## 2. Interim submission (40 points)

### Status: rebuilt and ready for upload (28 Nov 2026)

Completed on engine data:

- `data/engine_data.csv` registered; `reports/engine_data_registration.json` written.
- `scripts/engine_eda.py` produced Figures 1–5 and `reports/engine_eda_summary.json`.
- `scripts/prepare_engine_data.py` persisted 13,673 / 2,930 / 2,931 rows with
  `split_manifest.json`.
- `scripts/tune_engine_models.py` and the executed notebook tuned RF, GB and
  HGB, logged to MLflow, and saved `models/engine_best.joblib`.
- 38-page PDF with 11 figures, 11 tables, page numbers and code appendix;
  executed HTML notebook with 19 code cells, 24 analysis cells, 11 inline figures and 0 errors.
- Both files copied to `…/Dr/capstone/interim/submission/`.
- Remaining: cover fields (programme/cohort, repository URL) and the portal upload.

### If the interim is **not yet submitted**

Do the dataset switch before submitting. Reusing the existing structure is fast
because the pipeline stages already exist; only the schema, EDA and numbers
change.

| Day | Work | Output |
|---|---|---|
| 1 | Put `engine_data.csv` in `data/`; rewrite `register_data.py` expected columns and ranges; print summary | `reports/data_registration.json` |
| 1 | Rewrite `prepare_data.py` for the 7-column schema; stratified 80/20 or 70/15/15 split; manifest | `data/processed/*.csv` |
| 2 | New EDA: univariate, bivariate, multivariate for six sensors; insights on oil pressure, coolant temperature, RPM | Figures 1–8 |
| 2 | Tune Random Forest, Gradient Boosting, XGBoost (or HistGradientBoosting); log to MLflow; save best | `models/best_model.joblib`, `reports/tuning_results.json` |
| 3 | Regenerate the executed notebook, HTML and PDF with the engine numbers | `Raj_MotorWatch_InterimReport.pdf`, `Raj_MotorWatch_Notebook.html` |

**Interim rubric coverage:** registration 6, EDA 10, preparation 10, model +
tracking 8, report quality 6. All four technical areas already have working code
and tests; this is a re-skin plus new numbers, not a rebuild.

### If the interim is **already submitted on AI4I**

Do not resubmit. Keep the interim as submitted, and in the final report add a
short "dataset note" explaining that the interim used AI4I and the final uses the
official engine data. Then run the full engine pipeline for the final. This is
honest but weaker; only choose it if the portal is already closed.

**Fallback if the mentor confirms AI4I is approved:** keep AI4I for both
submissions, attach the approval note to the report, and spend the saved time on
deployment and Actions, which carry 35 of the 60 final points.

---

## 3. Final submission (60 points)

### Status: code and report built, deployment blocked (28 Nov 2026)

Completed:

- Streamlit Predict page (`pages/1_Predict.py`) loads the committed engine model
  from a repository-relative path, collects six inputs into a DataFrame and shows
  a recommendation.
- `pipeline.yml` runs register → EDA → prepare → artifact hand-off → tune →
  commit-back to `main` (`contents: write`, `[skip ci]`).
- Frozen test split hash verified and scored once: `reports/engine_final_metrics.json`
  (ROC-AUC 0.699, PR-AUC 0.798, precision 0.660, recall 0.944, F1 0.777).
- Final PDF: 13 pages (≤25), 5 numbered figures, 13 numbered tables plus
  appendices, confidence intervals, evidence tiers, model card and data dictionary.
- Interim PDF: 12 pages (within 10–15), 6 figures, 8 tables, code in appendix only.
- Both PDFs and the executed HTML copied to the Drive submission folders. Clean
  `upload/` subfolders contain the exact rubric filenames to submit. A single
  consolidated folder with every interim item is at
  `…/Dr/capstone/interim/ALL_INTERIM_DOCS/` (with its own `README.txt`).
- Repo pushed via deploy key; CI and ML Pipeline green; app deployed; three
  evidence screenshots captured (`docs/evidence/`).

Cover fields confirmed: learner, programme (PGP-AIML capstone), interim 6 December 2026 and final 20 December 2026.

### 3.1 Workstreams mapped to the rubric

| Workstream | Rubric | Pts | Deliverable |
|---|---|---|---|
| W1 Data and EDA | Registration + EDA + preparation | 9 | Validated `data/engine_data.csv`, EDA figures, persisted splits |
| W2 Model and tracking | Model building | 6 | Tuned model, MLflow run, saved artifact |
| W3 Streamlit app | Deployment | 12 | App loads the committed model, takes sensor inputs into a DataFrame, shows prediction; `requirements.txt`; public URL |
| W4 GitHub Actions | Automated workflow | 15 | `pipeline.yml`: install → validate → prepare → train → evaluate → upload artifacts → commit updated metrics/model back to `main` |
| W5 Output evidence | Output evaluation | 8 | Repo link, folder screenshot, workflow-run screenshot, app link, app screenshot |
| W6 Report and insights | Actionable insights + quality | 10 | Final PDF with numbered figures/tables, business recommendations, appendix |

### 3.2 What the Streamlit app must add

The current app is a monitoring dashboard. The rubric asks for an input-driven
prediction app:

1. A **Predict** page with six numeric inputs (RPM, oil pressure, fuel pressure,
   coolant pressure, oil temperature, coolant temperature).
2. Build a one-row `pandas.DataFrame` from those inputs.
3. Load `models/best_model.joblib` from the repository (not a local absolute
   path).
4. Show the predicted class, probability, and a plain-language recommendation.
5. Keep the existing monitoring/MLOps panels as secondary tabs; they demonstrate
   depth but do not replace the input form.

### 3.3 What `pipeline.yml` must do

```yaml
name: ML Pipeline
on:
  push:
    branches: [main]
  workflow_dispatch:
permissions:
  contents: write
jobs:
  pipeline:
    runs-on: ubuntu-latest
    steps:
      - checkout
      - setup-python 3.12 + cache
      - install requirements.txt
      - validate data            # scripts/register_data.py
      - prepare splits           # scripts/prepare_data.py
      - train + tune             # scripts/train_pipeline.py
      - evaluate                 # metrics JSON
      - upload artifacts         # model, metrics, figures
      - commit updated artifacts back to main with GITHUB_TOKEN ([skip ci])
```

The commit-back step is what satisfies "automatically push code updates to the
main branch". It must use `contents: write` and skip itself to avoid a loop.

### 3.4 Six-week schedule (28 Nov 2026 → 4 Jan 2027)

| Week | Dates | Focus | Exit criterion |
|---|---|---|---|
| 1 | 28 Nov – 4 Dec | D1–D5 decisions; engine data registration, EDA, splits; interim submission | Interim files uploaded (or confirmed submitted) |
| 2 | 5 – 11 Dec | Model tuning + MLflow; Streamlit Predict page; local end-to-end run | App predicts from manual inputs locally |
| 3 | 12 – 18 Dec | `pipeline.yml` end to end; artifact commit-back; first deploy to Streamlit Cloud | Green workflow run + public app URL |
| 4 | 19 – 25 Dec | Evidence pack (screenshots, folder structure, workflow log); final report draft | Draft PDF with all rubric sections |
| 5 | 26 Dec – 1 Jan | Report polish, numbered figures/tables, insights, appendix; reviewer dry run | PDF + HTML finalised |
| 6 | 2 – 4 Jan | Buffer, viva rehearsal, submission | Both files and both links submitted |

If the interim deadline is earlier, compress Week 1 to three days; the engine
re-skin is mechanical because the pipeline stages and tests already exist.

---

## 4. Evidence checklist for the final portal

- [ ] GitHub repository URL.
- [ ] Screenshot of the repository folder structure.
- [ ] Screenshot of a successful `pipeline.yml` run (all steps green).
- [ ] Streamlit Community Cloud app URL.
- [ ] Screenshot of the deployed app making a prediction.
- [ ] `requirements.txt` committed.
- [ ] Model artifact committed and loaded by the app by relative path.
- [ ] Final report PDF with numbered pages, figures and tables; code in appendix.
- [ ] Executed notebook HTML (if still required by the final brief).
- [ ] Actionable insights section written for a business reader.
- [ ] All four report files named exactly as the portal requires.

---

## 5. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Dataset mismatch (AI4I vs engine data) | High — report rejected or penalised | Switch primary dataset now; keep AI4I as an appendix |
| Codespaces used as the "deployment" | High — loses 12 + 8 points | Deploy on Streamlit Community Cloud; use Codespaces only for development |
| `pipeline.yml` only tests, does not commit back | High — loses part of 15 points | Add the `contents: write` commit-back step with `[skip ci]` |
| App reads local absolute paths | Deployment fails | Load model/data with `Path(__file__).parents[1]`; commit a small demo sample |
| Private repo blocks Streamlit Cloud | No public URL | Authorise Streamlit's GitHub app, or make the repo public after grading |
| Target definition ambiguous (0/1) | Wrong labels and inverted metrics | Confirm with mentor; document the mapping used |
| Interim already submitted on AI4I | Inconsistency in final | Add a dataset note; do not silently mix numbers |
| Time lost to report polish | Missing evidence screenshots | Capture screenshots at every milestone, not at the end |

---

## 6. What I can do next, in order

1. Fill the interim cover fields and submit the two files. **Interim work done.**
2. Add the Streamlit Predict page (six inputs → DataFrame → committed model).
3. Create `pipeline.yml` with the full ML steps and `contents: write` commit-back.
4. Resolve D2, create the GitHub repo and push.
5. Deploy to Streamlit Community Cloud and capture the evidence pack.
6. Score the frozen engine test split once, then regenerate the final report.

**Blocking inputs from you:** D2 (GitHub owner/credentials), D4 (exact dates).
Everything else can proceed without waiting.
