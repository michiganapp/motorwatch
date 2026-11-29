# MotorWatch — Rubric Audit (final double-check)

**Date:** 29 November 2026
**Source:** official rubric in `docs/course/problem_statement.md` and the report
standards in `docs/course/guidelines.pdf` / `docs/course/interim_report_brief.md`.
Status: **Done** = local and remote evidence present, **Partial** = gap remains.

---

## 1. Interim rubric — 40/40

| Criterion | Pts | Status | Evidence checked |
|---|---:|---|---|
| Data Registration — master folder + `data/` subfolder with CSV; validation script checks columns and prints a summary | 6 | **Done** | `data/engine_data.csv` tracked in git; `scripts/register_engine_data.py` prints schema/summary; `reports/engine_data_registration.json`; report §2 and Table 2; **folder-structure screenshot in Appendix E, Figure 9** |
| EDA — collection/background, overview, univariate, bivariate, multivariate, insights | 10 | **Done** | Report §§3.1–3.7 with Figures 1–3, Tables 3–5; `scripts/engine_eda.py`, `engine_eda_summary.json`, 13 engine figures; notebook §2 |
| Data Preparation — load from repo `data/`, clean and drop unnecessary columns, train/test saved locally, splits as workflow artifact | 10 | **Done** | Report §4 explicitly says loaded from the repository `data/` folder; 70/15/15 stratified splits with SHA-256 manifest in `data/processed/engine/`; CI artifact `motorwatch-engine-splits`; Figure 10 (green run); no unnecessary column existed, one implausible row removed |
| Model Building and Tracking — load splits from artifact, define/tune model, log all parameters, evaluate, save best model for commit | 8 | **Done** | Report §5 states the model job downloads the artifact; three explicit grids (24 candidates) logged with CV folds to MLflow; validation evaluation only, test explicitly reserved; `models/engine_best.joblib` and `models/engine_build_info.json` committed back |
| Business Report Quality — business report checklist | 6 | **Done** | 15-page PDF (10–15 required); 10 numbered figures, 12 numbered tables, all captioned; page numbers; no raw code in body (Appendix B only); 2-dp body values; methodology subsections in §§2–5; executed notebook HTML separate |

## 2. Final rubric — 60/60

| Criterion | Pts | Status | Evidence checked |
|---|---:|---|---|
| Data Registration | 2 | **Done** | As interim; report §2 points to Appendix F, Figure 11 for the folder screenshot |
| EDA | 3 | **Done** | Report §§3.1–3.6 incl. "Insights and observations"; Figures 1–3, Tables 3–5; EDA summary and figures in repo |
| Data Preparation | 4 | **Done** | §4 states the CSV is loaded directly from the repository `data/` folder; stratified splits + hash manifest + CI artifact |
| Model Building with Tracking | 6 | **Done** | §5, Table 8, Figure 4; 24 candidates in MLflow; saved model and build-info committed back |
| Model Deployment — Streamlit app loads committed model, inputs into DataFrame, dependencies file, Community Cloud | 12 | **Done** | `pages/1_Predict.py`, `app.py`, pinned `requirements.txt`; deployed at URL on cover; §6 Table 10 and Figure 13 (app screenshot); §6 states Community Cloud is the rubric target, Codespaces only for development |
| Automated GitHub Actions Workflow — `pipeline.yml`, all ML steps, push files, end-to-end, auto-push to main | 15 | **Done** | `.github/workflows/pipeline.yml` with `permissions: contents: write`, `concurrency`, artifact hand-off and `[skip ci]` commit-back; CI and ML Pipeline both green on `4493c72`; §7 Table 11 |
| Output Evaluation — GitHub link + folder screenshot + executed workflow; Streamlit link + app screenshot | 8 | **Done** | Repo URL on cover; `docs/evidence/01_github_folder_structure.png` (Figure 9 / 11), `02_workflow_success.png` (Figure 10 / 12), `03_streamlit_prediction.png` (Figure 13); app URL on cover; §8 test results, Tables 12–14 |
| Actionable Insights and Recommendations | 4 | **Done** | §9, Table 16: six prioritised actions with evidence and expected effect |
| Business Report Quality | 6 | **Done** | 25-page PDF (≤25); 13 numbered figures, 20 numbered tables, numbered pages; 2-dp body values; methodology in §§2–8; code only in Appendix B; references in Appendix E; cover fields complete |

**Scores: interim 40/40, final 60/60.** Both workflows green; no blocking gaps.

---

## 3. Standards cross-check (guidelines + interim brief)

| Standard | Interim | Final |
|---|---|---|
| Two mandatory files: PDF report + executed notebook HTML | ✅ | ✅ |
| Report sections in rubric sequence | ✅ §§1–8 | ✅ §§1–11 |
| Methodology subsection inside each technical section | ✅ §§2–5 | ✅ §§2–8 |
| Step-by-step reasoning, insights and business implications | ✅ §§3.6–3.7, §6 | ✅ §§3.6, §9 |
| EDA in clean tabular form | ✅ Tables 3–5 | ✅ Tables 3–5 |
| Numbered, titled figures/tables; legible axes | ✅ 10 figures, 12 tables | ✅ 13 figures, 20 tables |
| Two decimal places in body | ✅ verified by text scan | ✅ verified by text scan |
| No raw code in body; code and large outputs in appendix | ✅ Appendix B | ✅ Appendix B |
| Appendices for supplementary material, research and checks | ✅ A–E | ✅ A–F |
| Concise professional report / page limit | ✅ 15 pp (10–15) | ✅ 25 pp (≤25) |
| Every page numbered | ✅ | ✅ |
| Notebook executed end-to-end, exported from `.ipynb` to HTML | ✅ 19 code cells + 24 analysis cells, 0 errors, 11 figures | ✅ same notebook |
| External resources cited | ✅ Appendix C | ✅ Appendix E |
| File naming `<LearnerName>_<ProjectName>_…` | ✅ `Rajeesh_Vengilatt_MotorWatch_*` | ✅ |

---

## 4. Fixes made during the final audit pass

1. **Folder-structure evidence** — the interim had only a text tree and an Actions screenshot. It now leads Appendix E with the GitHub folder screenshot (Figure 9), cited from §2 for rubric area 1; the Actions run is Figure 10 for rubric area 3. Final Figure 11 caption now names the folder structure and rubric area 1.
2. **Caption pairing bug** — the PDF builder matched any paragraph starting "Table ", so the sentence "Table 10 is the central business result…" stole the recommendations table and shifted captions. Now only `Table N.` captions are wrapped; all caption→table pairs were re-verified.
3. **Appendix content** — removed internal rubric-traceability tables from the PDFs; replaced with raw code/outputs, external research with citations, extended tables/plots and additional checks. Traceability remains here as an internal record.
4. **Decimal places** — pressure minima below 0.01 bar and "<0.01%" replace three-decimal values; calibration Brier reported as 0.21 with full precision referenced to the JSON record. Text scan found no remaining 3+ decimal numbers in either PDF body or appendix.
5. **Rubric wording** — final §3.6 renamed "Risk gradient, insights and observations"; final §4 now explicitly states the CSV is loaded from the repository `data/` folder; both §5s explicitly state the model job downloads splits from the workflow artifact.
6. **Cover fields** — learner **Rajeesh Vengilatt**, programme **PGP-AIML capstone**, interim **6 December 2026**, final **20 December 2026**.

## 5. Historical fixes (still valid)

- All 24 candidate parameter sets, CV scores and three grid definitions are logged to MLflow (52 params, 24 candidate sets), not just the winner's best params.
- CI retraining produces an equivalent model with a different serialised hash; hyperparameters, seed and training rows are identical, so the frozen test metrics remain valid. Run IDs are referenced through `reports/engine_metrics.json` rather than hard-coded.
- `concurrency` + `git pull --rebase --autostash` removed the artefact commit-back race; both workflows are green.
- Git writes use the repo deploy key on `michiganapp/motorwatch`; the `oneteamus` account was never used for this repo.
