<div class="cover" markdown="1">

<div class="cover-top" markdown="1">

# MotorWatch

## Final Project Report

### A reproducible predictive-maintenance pipeline on official engine sensor data

</div>

<div class="cover-meta" markdown="1">

Learner
:   Rajeesh Vengilatt

Programme / cohort
:   PGP-AIML capstone

Report date
:   4 January 2027

Repository
:   github.com/michiganapp/motorwatch

Application
:   motorwatch-4nfu79jnnwa3jtzdn8uv3h.streamlit.app

</div>

<div class="cover-foot" markdown="1">

**Evaluation note.** The frozen test split was scored once; its SHA-256 hash was verified before evaluation.

</div>

</div>

<div class="page-break"></div>

## Executive summary

This project delivers an end-to-end predictive-maintenance pipeline on the capstone's official `engine_data.csv`: data registration, EDA, leakage-safe preparation, tuned and tracked models, a reviewer-facing Streamlit predictor, and a GitHub Actions workflow that commits updated artefacts back to main.

The dataset has 19,535 readings, six engine sensors and a binary condition label (63.05% faulty). Fault rate falls from 88.3% in the lowest RPM decile to 42.5% in the highest; temperatures differ by less than one degree between classes. Four physical ratio features were added and a stratified 70/15/15 split was persisted with hashes. Random Forest, Gradient Boosting and HistGradientBoosting were tuned with 3-fold cross-validation; **Gradient Boosting** was selected at validation ROC-AUC 0.70.

On the frozen test split the model reached **ROC-AUC 0.70**, **PR-AUC 0.80**, **accuracy 0.66**, **precision 0.66**, **recall 0.94** and **F1 0.78**. Isotonic calibration did not improve Brier score (0.21 versus 0.21 uncalibrated, against a 0.23 baseline). The operating point favours recall: 901 healthy readings are flagged for 1,745 faulty ones. The model is a decision aid, not an autonomous controller.

The key finding is that six instantaneous sensors do not support a high-precision alarm. The recommendation is to use low RPM and rising fuel pressure as inspection triggers, collect service history and time-ordered readings, and keep human review in the loop.

## 1. Business problem and objectives

Unplanned engine failures cost money, downtime and safety. The brief asks for a pipeline that analyses engine data, tunes models, automates deployment with GitHub Actions and Streamlit, and supports proactive maintenance. Four questions guide the work: can the data be registered and prepared reproducibly (RQ1), can model selection be audited (RQ2), can the model be served through an input-driven app (RQ3), and can an end-to-end workflow commit artefacts back to main (RQ4)?

Lead-time and remaining-useful-life claims are excluded: the data has no timestamps or engine identifiers. Earlier AI4I and simulator work remains in the repository for provenance but is not the submitted evidence.

## 2. Data Registration and Governance

**Methodology.** The canonical file `data/engine_data.csv` is validated by `scripts/register_engine_data.py`, which checks the seven columns, numeric sensors, binary target, ranges and prevalence, and writes `reports/engine_data_registration.json`. One coolant reading of 195.53 °C is flagged and removed in preparation. The label follows the problem statement (1 = faulty). No personal data is used.

**Table 1. Registration and split summary.**

| Item | Value |
|---|---|
| Rows / columns | 19,535 / 7 |
| Faulty / healthy | 12,317 (63.05%) / 7,218 |
| Missing values / duplicates | 0 / 0 |
| Train / validation / test rows | 13,673 / 2,930 / 2,931 |
| Faulty rate per split | ≈63% (stratified) |
| Test hash | `ebacbffe3932cde0…` |

## 3. Exploratory Data Analysis

**Methodology.** Univariate, bivariate and multivariate views were produced from the registered CSV; figures are saved at 200 dpi.

### 3.1 Data collection and background

The capstone brief supplied `engine_data.csv` for small and large engines; it has
six sensor readings and a binary condition label, with no timestamps or engine
identifiers. Collection and registration details are in notebook Section 1 and
`reports/engine_data_registration.json`.

### 3.2 Data overview

The registered file has 19,535 rows, 7 columns and 63.05% faulty readings; see
Table 1. All EDA figures are generated from this registered CSV.

### 3.3 Univariate analysis

The class-balance and sensor-distribution figures show that faulty readings are
the majority and that only the RPM distribution shifts visibly between classes.

### 3.4 Bivariate analysis

Faulty engines have mean RPM 736 versus 885 for healthy engines and slightly
higher fuel pressure (6.90 vs 6.24 bar); temperatures differ by less than one
degree.

### 3.5 Multivariate analysis

![Figure 1 — Sensor correlation matrix](reports/figures/engine_04_correlation_heatmap.png)

**Figure 1.** RPM has the largest association with condition (−0.27); no other sensor exceeds ±0.12.

**Table 2. EDA findings and business meaning.**

| Finding | Evidence | Business meaning |
|---|---|---|
| Fault rate falls with RPM | 88.3% → 42.5% across deciles | Low-RPM operation merits inspection |
| Fuel pressure slightly higher when faulty | 6.90 vs 6.24 bar | Useful in combination only |
| Temperatures nearly equal | ≤ 1 °C class difference | Temperature-only alerts would fail |

### 3.6 Insights and observations

Low RPM is the clearest risk marker; pressures help only in combination;
temperatures cannot support a standalone alert; and the absence of timestamps
rules out lead-time claims.

## 4. Data Preparation

**Methodology.**

Four ratio features were derived: `temp_diff`, `fuel_coolant_ratio`,
`oil_fuel_ratio` and `rpm_per_oil_pressure`. No identifier or constant column
existed, so no column was dropped. The 70/15/15 split is stratified and
persisted with SHA-256 hashes; the test hash is verified again before final
scoring. CI passes the split directory between jobs as the
`motorwatch-engine-splits` artifact.

## 5. Model Building with Experimentation Tracking

**Methodology.** Three approved ensembles were tuned with explicit grids and stratified 3-fold cross-validation, selecting by ROC-AUC. The best configuration per family was refitted and scored once on validation, then saved with joblib. All 24 candidate parameter sets, their CV scores and the three grid definitions were logged to MLflow run `reports/engine_metrics.json`.

**Table 3. Tuning results.**

| Model | Candidates | CV ROC-AUC | Validation ROC-AUC | Validation F1 |
|---|---|---|---|---|
| **Gradient Boosting** | 8 | **0.70** | **0.70** | **0.77** |
| HistGradientBoosting | 8 | 0.70 | 0.70 | 0.68 |
| Random Forest | 8 | 0.69 | 0.69 | 0.71 |

![Figure 2 — Tuned model comparison](reports/figures/engine_06_model_comparison.png)

**Figure 2.** The three families are within 0.01 ROC-AUC; Gradient Boosting leads on both CV and validation.

**Table 4. Selected configuration.**

| Item | Value |
|---|---|
| Hyperparameters | learning_rate 0.03, max_depth 2, n_estimators 300 |
| Features / validation threshold | 6 sensors + 4 ratios / 0.43 |
| Saved artefact / MLflow run | `models/engine_best.joblib` · `reports/engine_metrics.json` |

## 6. Model Deployment

**Methodology.** The Streamlit predictor (`pages/1_Predict.py`) loads the committed model by a repository-relative path, collects six numeric sensor inputs into a single-row `pandas.DataFrame`, applies the same feature engineering as training, and shows the class, probability and a plain-language recommendation. `requirements.txt` pins all dependencies. `app.py` links to the predictor and retains the operations console as secondary evidence.

**Streamlit Community Cloud is the deployment target required by the rubric.** GitHub Codespaces is only a development/viva environment: its forwarded URL is temporary and access-controlled, so it cannot satisfy the "link + screenshot" criterion. Hugging Face is not used.

**Table 5. Deployment checklist.**

| Requirement | State |
|---|---|
| Model loaded from repository path | Implemented |
| Inputs saved into a DataFrame | Implemented |
| `requirements.txt` committed | Yes |
| Community Cloud URL and screenshot | Deployed; URL on cover, screenshot in `docs/evidence/` |

## 7. Automated GitHub Actions Workflow

**Methodology.** `.github/workflows/pipeline.yml` declares `permissions: contents: write` and runs each ML step in order. The splits are handed to the model job as an artifact, and updated artefacts are committed back to main with `[skip ci]` to avoid a loop.

**Table 6. Workflow steps.**

| # | Step | Command / action |
|---|---|---|
| 1 | Checkout, Python 3.12, install | `actions/checkout@v4`, `setup-python@v5`, `pip install -r requirements.txt` |
| 2 | Lint and test | `ruff check .`, `pytest -q` |
| 3 | Register, EDA, prepare | `register_engine_data.py`, `engine_eda.py`, `prepare_engine_data.py` |
| 4 | Publish / download splits | artifact `motorwatch-engine-splits` |
| 5 | Tune, track, save | `tune_engine_models.py` |
| 6 | Commit back | `git add` → `git commit -m "... [skip ci]"` → `git push` |

## 8. Output Evaluation and Results

**Methodology.** `scripts/evaluate_engine_final.py` verified the recorded test hash, fitted isotonic calibration on validation only, chose the operating point on validation and scored the test split once.

**Table 7. Final test results (n = 2,931; 1,848 faulty).**

| Metric | Raw model | Calibrated |
|---|---|---|
| Threshold | 0.43 | 0.41 |
| Accuracy / precision / recall / F1 | 0.66 / 0.66 / 0.94 / 0.78 | 0.66 / 0.66 / 0.94 / 0.78 |
| ROC-AUC / PR-AUC | **0.70 / 0.80** | 0.70 / 0.79 |
| Brier / log-loss | **0.21 / 0.60** | 0.21 / 0.61 |
| Brier baseline (prevalence) | 0.23 | 0.23 |

**Table 8. Wilson 95% confidence intervals.**

| Metric | Estimate | 95% CI |
|---|---|---|
| Precision | 0.66 | 0.64 – 0.68 |
| Recall | 0.94 | 0.93 – 0.95 |
| Accuracy | 0.66 | 0.64 – 0.67 |

![Figure 3 — Test confusion matrix](reports/figures/engine_12_test_confusion.png)

**Figure 3.** Test confusion matrix: TN 182, FP 901, FN 103, TP 1,745.

![Figure 4 — Validation versus test](reports/figures/engine_13_validation_test.png)

**Figure 4.** Validation and test metrics are close, so there is no split-specific result.

![Figure 5 — Permutation importance](reports/figures/engine_11_importance.png)

**Figure 5.** Permutation importance: RPM dominates, fuel pressure and the oil-pressure ratio follow.

Calibration fitted on only 2,930 validation rows did not improve test Brier; the report uses the raw scores. Evidence tiers: Tier 1 = real engine data (reported here); Tier 2 = earlier simulator, not submitted; Tier 3 = no run-to-failure data collected.

**Table 9. Evidence pack for submission.**

| Artefact | State |
|---|---|
| Repository link and folder screenshot | `michiganapp/motorwatch`; `docs/evidence/01_github_folder_structure.png` |
| Successful `pipeline.yml` run screenshot | ML Pipeline #5; `docs/evidence/02_workflow_success.png` |
| Community Cloud link and app screenshot | URL on cover; `docs/evidence/03_streamlit_prediction.png` |
| Final PDF and executed notebook HTML | Built |

## 9. Actionable insights and recommendations

1. **Use low RPM as triage, not a verdict.** The bottom decile fails 88% of the time, but the top decile still fails 43%.
2. **Do not build temperature-only alerts.** Class medians differ by less than one degree.
3. **Set the threshold from inspection cost.** The current point flags 94% of faulty and 83% of healthy readings.
4. **Collect time-ordered data next.** The three models differ by < 0.02 ROC-AUC; more tuning of the same six sensors will not transform performance.
5. **Keep a human in the loop.** With ROC-AUC 0.70 and Brier 0.21, the output should prioritise inspection, not replace the decision.

## 10. Limitations and ethics

The six sensors explain only part of the label; ROC-AUC 0.70 is the observed ceiling across three families. Brier 0.21 barely beats the 0.23 baseline, so probabilities should not be read as failure likelihoods. There is no time dimension. The label mapping follows the problem statement. Only one dataset and split were used, and deployment evidence is pending.

No personal data is used. The app is a decision aid: it must not autonomously stop equipment or be used in a safety-critical context. False positives consume inspection time; false negatives risk breakdowns. The chosen threshold favours recall, which should be reviewed with operations before production use.

## 11. Conclusion and future work

MotorWatch has a complete, reproducible pipeline on the official data: validated data, EDA, leakage-safe splits, tuned and tracked models, one frozen test evaluation, a Streamlit predictor and an end-to-end Actions workflow. The honest conclusion is a modest ranking signal, not a deployable high-precision alarm. Future work should prioritise service history and time-ordered readings over further tuning.

<div class="page-break"></div>

## Appendix A — Reproduction commands

```bash
.venv/bin/python scripts/register_engine_data.py
.venv/bin/python scripts/engine_eda.py
.venv/bin/python scripts/prepare_engine_data.py
.venv/bin/python scripts/tune_engine_models.py
.venv/bin/python scripts/evaluate_engine_final.py   # run ONCE
.venv/bin/python scripts/build_final_figures.py
.venv/bin/streamlit run app.py
.venv/bin/pytest -q && .venv/bin/ruff check .
```

## Appendix B — Core code (abbreviated)

```python
# pages/1_Predict.py — inputs → DataFrame → committed model
reading = pd.DataFrame([{"Engine rpm": rpm, "Lub oil pressure": oil_pressure,
                         "Fuel pressure": fuel_pressure, "Coolant pressure": coolant_pressure,
                         "lub oil temp": oil_temp, "Coolant temp": coolant_temp}])
X = add_engine_features(reading)[FEATURES]
probability = float(model.predict_proba(X)[0, 1])
```

The full source and the executed notebook HTML are separate repository artefacts.

## Appendix C — Rubric traceability

**Table 10. Final rubric coverage.**

| Criterion | Points | Evidence |
|---|---|---|
| Data registration | 2 | Section 2, registration JSON |
| EDA | 3 | Section 3, Figure 1 |
| Data preparation | 4 | Section 3, split manifest and artifact |
| Model building and tracking | 6 | Section 4, MLflow run and saved model |
| Model deployment | 12 | Section 5, predictor and requirements |
| Automated workflow | 15 | Section 6, `pipeline.yml` commit-back |
| Output evaluation | 8 | Section 7, links and screenshots (pending) |
| Actionable insights | 4 | Section 8 |
| Business report quality | 6 | This PDF, numbered figures/tables, appendix |

## Appendix D — Data dictionary and model card

**Table 11. Data dictionary (`engine_data.csv`).**

| Field | Type | Range after cleaning | Meaning |
|---|---|---|---|
| Engine rpm | integer | 61–2,239 | Crankshaft speed |
| Lub oil pressure | float | 0–7.27 bar | Lubricating-oil pressure |
| Fuel pressure | float | 0–21.14 bar | Fuel supply pressure |
| Coolant pressure | float | 0–7.48 bar | Coolant pressure |
| lub oil temp | float | 71.32–89.58 °C | Oil temperature |
| Coolant temp | float | 61.67–120 °C | Coolant temperature |
| Engine Condition | binary | 0 / 1 | 0 healthy, 1 faulty |

**Table 12. Model card.**

| Item | Value |
|---|---|
| Model | Gradient Boosting: 300 trees, depth 2, learning rate 0.03 |
| Inputs | Six sensors + four ratios |
| Training data | 13,673 rows (stratified 70%) |
| Intended use | Prioritise inspection; decision aid only |
| Out of scope | Autonomous control, lead time, RUL, safety-critical use |
| Test ROC-AUC / PR-AUC | 0.70 / 0.80 (raw) |
| Test precision / recall | 0.66 / 0.94 at threshold 0.43 |
| Limitations | Weak signal, poor calibration, no time dimension |
| Lineage | `models/engine_best.joblib`, MLflow `reports/engine_metrics.json` |

## Appendix E — Analysis evidence index

**Table 13. Detailed analysis locations.**

| PDF section | Executed notebook | Machine record |
|---|---|---|
| §2–3 Data and EDA | Notebook §§1–2 | `reports/engine_data_registration.json`, `engine_eda_summary.json`, figures `engine_01–05` |
| §4 Model and tracking | Notebook §4 | MLflow run above, `reports/engine_metrics.json` |
| §7 Final test | — (scored once) | `reports/engine_final_metrics.json`, figures `engine_12–13` |
| §5 Deployment | — | `pages/1_Predict.py`, `requirements.txt` |
| §6 Workflow | — | `.github/workflows/pipeline.yml` |
