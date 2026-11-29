<div class="cover" markdown="1">

<div class="cover-top" markdown="1">

# MotorWatch

## Interim Project Report

### Predictive maintenance on official engine sensor data

</div>

<div class="cover-meta" markdown="1">

Learner
:   Rajeesh Vengilatt

Programme / cohort
:   PGP-AIML capstone

Report date
:   28 November 2026

Repository
:   github.com/michiganapp/motorwatch

</div>

<div class="cover-foot" markdown="1">

**Scope.** Data registration → EDA → data preparation → model building with experimentation tracking. Test evaluation is reserved for the final report.

</div>

</div>

<div class="page-break"></div>

## Executive summary

Unplanned engine failure causes downtime, expensive repairs and safety risk. MotorWatch is a reproducible pipeline that turns six engine sensors into a condition signal. This interim submission covers the four rubric areas up to experimentation tracking.

The official dataset `engine_data.csv` contains **19,535 readings**: 12,317 faulty (63.05%) and 7,218 healthy, with no missing values. EDA found a weak but usable signal — fault rate falls from **88.3%** in the lowest RPM decile to **42.5%** in the highest — while temperatures differ by less than one degree between classes. One implausible coolant reading (195.53 °C) is flagged at registration and removed in preparation.

The cleaned data is split 70/15/15 and persisted with SHA-256 hashes; CI publishes the splits as a workflow artifact. Three approved tree ensembles were tuned with stratified 3-fold grid search. **Gradient Boosting** was selected at validation ROC-AUC **0.70** and PR-AUC **0.80**. It is saved to `models/engine_best.joblib`, with every parameter and metric logged to MLflow.

The honest conclusion is that the signal is limited: validation accuracy 0.67 is only three points above the 63% majority baseline. The model is a decision aid, not a deployable high-precision detector.

## 1. Business problem and objectives

The capstone problem statement asks for a pipeline that analyses engine sensor data, builds and tunes models, and automates deployment for proactive failure prevention. Available sensors are RPM, lubricating-oil pressure, fuel pressure, coolant pressure, oil temperature and coolant temperature; the label is `Engine Condition` (0 = healthy, 1 = faulty).

A missed failure leaves an engine running toward a breakdown; an unnecessary inspection consumes technician time and erodes trust in alerts. The operating point is therefore a business choice, not just a statistical one. The interim objectives are to register trustworthy data (O1), understand the condition signal (O2), prepare data reproducibly (O3), and tune and track a model (O4). Test-set evaluation, calibration and deployment are deferred to the final report.

## 2. Data registration

**Methodology.** `scripts/register_engine_data.py` loads the canonical `data/engine_data.csv`, checks all seven expected columns, numeric sensor dtypes, a binary target, plausible operating ranges and a plausible faulty rate, then writes `reports/engine_data_registration.json`. Range breaches are allowed for at most 0.1% of rows so isolated sensor faults are flagged rather than silently accepted.

**Table 1. Registration checks.**

| Check | Result |
|---|---|
| Rows / columns | 19,535 / 7 |
| Faulty / healthy | 12,317 (63.05%) / 7,218 (36.95%) |
| Missing values | 0 |
| Sensor ranges | One coolant reading of 195.53 °C flagged |
| Binary target, plausible prevalence | Pass |

**Table 2. Sensor summary (all readings).**

| Sensor | Min | Mean | Max |
|---|---|---|---|
| Engine rpm | 61 | 791.24 | 2,239 |
| Lub oil pressure (bar) | 0.00 | 3.30 | 7.27 |
| Fuel pressure (bar) | 0.00 | 6.66 | 21.14 |
| Coolant pressure (bar) | 0.00 | 2.33 | 7.48 |
| Lub oil temp (°C) | 71.32 | 77.64 | 89.58 |
| Coolant temp (°C) | 61.67 | 78.43 | 195.53 |

Because faulty readings are the majority, an "always faulty" rule already scores 63%. Accuracy is therefore rejected as the headline metric.

## 3. Exploratory data analysis

**Methodology.** Univariate, bivariate and multivariate views were produced from the registered CSV; figures are saved at 200 dpi. ### 3.1 Data collection and background

The dataset `engine_data.csv` was supplied with the capstone brief. It contains
readings from small and large engines (vehicles, generators, compact machinery),
with six sensors and a binary condition label. It has no timestamp or engine
identifier, so it can support detection but not lead-time analysis. Full
collection details and registration output are in
`reports/engine_data_registration.json` and notebook Section 1.

### 3.2 Data overview

There are 19,535 rows, 7 columns, no missing values, and 63.05% faulty readings.
Table 2 gives the sensor ranges. All figures are generated from the registered
CSV into `reports/figures/`.

### 3.3 Univariate analysis

![Figure 1 — Engine condition balance](reports/figures/engine_01_class_balance.png)

**Figure 1.** Faulty readings are the majority class (63.05%), so accuracy is a weak headline metric.

### 3.4 Bivariate analysis

![Figure 2 — Sensor readings by condition](reports/figures/engine_03_sensor_by_condition.png)

**Figure 2.** Faulty engines run at lower RPM (mean 736 vs 885) and slightly higher fuel pressure (6.90 vs 6.24 bar). Temperatures differ by less than one degree.

### 3.5 Multivariate analysis

![Figure 3 — Correlation matrix](reports/figures/engine_04_correlation_heatmap.png)

**Figure 3.** RPM has the largest association with condition (−0.27); no other sensor exceeds ±0.12.

### 3.6 Insights and observations

(1) The bottom RPM decile fails at 88.3%, versus 42.5% in the top decile — low
RPM is the clearest risk marker. (2) Pressures add a weak, consistent signal but
are unsafe as standalone thresholds. (3) Temperatures barely separate the
classes; temperature-only alerts would mostly be false alarms. (4) There is no
timestamp or engine identifier, so the data supports detection, not lead-time
claims.

## 4. Data preparation

**Methodology.** `scripts/prepare_engine_data.py` loads the CSV directly from the repository's `data/` folder, removes the single implausible coolant reading, checks for duplicates (none found), derives four ratio features (`temp_diff`, `fuel_coolant_ratio`, `oil_fuel_ratio`, `rpm_per_oil_pressure`) and writes a stratified 70/15/15 split with a SHA-256 hash per split. All seven columns carry sensor or target information, so there was no unnecessary column to drop. A leakage guard rejects a non-finite matrix or the target in the feature list.

**Table 3. Persisted splits.**

| Split | Rows | Share | Faulty | Faulty rate |
|---|---|---|---|---|
| Train | 13,673 | 70% | 8,621 | 63.0% |
| Validation | 2,930 | 15% | 1,847 | 63.0% |
| Test | 2,931 | 15% | 1,848 | 63.0% |

**Table 4. Engineered features.**

| Feature | Formula | Physical meaning |
|---|---|---|
| temp_diff | Coolant − oil temperature | Thermal gap between coolant and oil |
| fuel_coolant_ratio | Fuel / coolant pressure | Fuel-to-coolant pressure balance |
| oil_fuel_ratio | Oil / fuel pressure | Lubrication-to-fuel pressure balance |
| rpm_per_oil_pressure | RPM / oil pressure | Speed per unit of oil pressure |

The rubric's train/test requirement is met and extended: the 70% train and 15%
test sets are saved locally, and a 15% validation split is added so model and
threshold selection never touches the test set. The `data` job uploads
`data/processed/engine/` as the `motorwatch-engine-splits` workflow artifact;
the `model` job downloads it before tuning. The artefact configuration is in
`.github/workflows/ci.yml`; the green workflow run is shown in Appendix E.

## 5. Model building with experimentation tracking

**Methodology.** Three approved ensembles were tuned with explicit grids and stratified 3-fold cross-validation on the training split, selecting by ROC-AUC (appropriate because the classes are not severely imbalanced). The best configuration per family was refitted and scored once on validation; the winner was saved with joblib. **Validation is the evaluation for the interim submission; the frozen test split is reserved for the final report and is not scored here.** All 24 candidate parameter sets and their CV scores, plus the three grid definitions, were logged to MLflow under `motorwatch-detection` (run ID in `reports/engine_metrics.json`).

**Table 5. Tuning results (3-fold CV on train; validation once).**

| Model | Candidates | CV ROC-AUC | Validation ROC-AUC | Validation F1 |
|---|---|---|---|---|
| **Gradient Boosting** | 8 | **0.70** | **0.70** | **0.77** |
| HistGradientBoosting | 8 | 0.70 | 0.70 | 0.68 |
| Random Forest | 8 | 0.69 | 0.69 | 0.71 |

![Figure 4 — Tuned model comparison](reports/figures/engine_06_model_comparison.png)

**Figure 4.** The three families are within 0.01 ROC-AUC; Gradient Boosting leads on both CV and validation.

**Table 6. Selected configuration and validation metrics.**

| Item | Value |
|---|---|
| Selected model | Gradient Boosting: learning_rate 0.03, max_depth 2, n_estimators 300 |
| Threshold (validation F1) | 0.43 |
| Accuracy / precision / recall / F1 | 0.66 / 0.66 / 0.95 / 0.78 |
| ROC-AUC / PR-AUC / Brier | 0.70 / 0.80 / 0.21 |
| Saved artefact / MLflow run | `models/engine_best.joblib` · `reports/engine_metrics.json` |

![Figure 5 — Validation precision–recall curve](reports/figures/engine_08_pr_curve.png)

**Figure 5.** Validation precision–recall curve (AP 0.80); the dashed line is the 63% prevalence baseline.

![Figure 6 — Permutation importance](reports/figures/engine_11_importance.png)

**Figure 6.** Permutation importance on validation: engine RPM dominates, followed by fuel pressure and the oil-pressure ratio. Source: `src/engine/train.py`; the same stored image is displayed in the executed notebook as Figure 11.

## 6. Business implications and recommendations

1. **Do not deploy on accuracy.** "Always faulty" scores 63%; the selected model scores 66.5%. Report ROC-AUC and the precision–recall trade-off instead.
2. **Use low RPM for triage, not verdicts.** The bottom decile fails 88% of the time, but the top decile still fails 43%.
3. **Avoid temperature-only alerts.** Class medians differ by less than one degree.
4. **Choose the threshold from cost.** The 0.43 point flags 95% of faulty readings but also 82% of healthy ones.
5. **Invest in better evidence.** The three models differ by less than 0.02 ROC-AUC; service history or time-ordered readings would add more value than further tuning.

## 7. Limitations and risks

The six sensors carry limited information (best ROC-AUC 0.70). Probabilities are poorly calibrated (Brier 0.21 versus 0.23 baseline). There is no time dimension, so no lead-time or remaining-useful-life claim is possible. The label mapping follows the problem statement, with no separate data dictionary supplied. Only one dataset and split were used, and the test set is intentionally unscored.

## 8. Conclusion and next steps

The interim pipeline meets all four rubric areas: data is registered and validated from one canonical path, EDA identifies low RPM as the main signal, preparation is reproducible and published as an artifact, and three models are tuned, tracked and compared with a saved winner. The final phase will calibrate the model, evaluate the frozen test split once, build the Streamlit predictor and the end-to-end GitHub Actions workflow.

<div class="page-break"></div>

## Appendix A — Reproduction commands

```bash
.venv/bin/python scripts/register_engine_data.py
.venv/bin/python scripts/engine_eda.py
.venv/bin/python scripts/prepare_engine_data.py
.venv/bin/python scripts/tune_engine_models.py
.venv/bin/python scripts/build_interim_notebook.py
.venv/bin/python scripts/build_report_pdf.py
.venv/bin/pytest -q && .venv/bin/ruff check .
```

The executed notebook (`notebooks/Raj_MotorWatch_Notebook.html`) is a separate deliverable, not part of this PDF.

## Appendix B — Core code (abbreviated)

The full source is in the repository. The essential registration and tuning logic is:

```python
# scripts/register_engine_data.py — validate then persist the summary
frame = load_engine()
summary = validate_engine(frame)
REGISTRATION_PATH.write_text(json.dumps(summary, indent=2))

# scripts/tune_engine_models.py — train, track and save
splits = load_engine_splits()
metrics = train_engine(splits["train"], splits["validation"])
```

## Appendix C — Rubric traceability

**Table 7. Where each criterion is evidenced.**

| Criterion | Points | Evidence |
|---|---|---|
| Data registration | 6 | Section 2; Tables 1–2; `reports/engine_data_registration.json` |
| EDA | 10 | Section 3; Figures 1–3; insights |
| Data preparation | 10 | Section 4; Tables 3–4; split manifest and CI artifact |
| Model building and tracking | 8 | Section 5; Tables 5–6; 24 logged candidates, MLflow run and saved model |
| Business report quality | 6 | This PDF, numbered figures/tables, appendix |

## Appendix D — Analysis evidence index

**Table 8. Where the detailed research and analysis can be inspected.**

| PDF section | Executed notebook | Machine record |
|---|---|---|
| §2 Registration | Notebook §1 | `reports/engine_data_registration.json` |
| §3 EDA | Notebook §2 | `reports/engine_eda_summary.json`, `reports/figures/engine_01–05.png` |
| §4 Preparation | Notebook §3 | `data/processed/engine/split_manifest.json`, CI artifact |
| §5 Model and tracking | Notebook §4 | MLflow run ID in `reports/engine_metrics.json`, `reports/engine_metrics.json` |

## Appendix E — Repository structure and workflow evidence

```text
motorwatch/
├── data/
│   ├── engine_data.csv
│   └── processed/engine/{train,validation,test}.csv + split_manifest.json
├── scripts/{register_engine_data,engine_eda,prepare_engine_data,tune_engine_models}.py
├── src/engine/{schema,data,features,eda,train}.py
├── models/engine_best.joblib
├── reports/figures/engine_*.png + engine_*.json
├── notebooks/Rajeesh_Vengilatt_MotorWatch_Notebook.{ipynb,html}
└── .github/workflows/{ci.yml,pipeline.yml}
```

![Figure 7 — Successful ML Pipeline run](docs/evidence/02_workflow_success.png)

**Figure 7.** GitHub Actions evidence: the `data` job publishes the
`motorwatch-engine-splits` artifact and the `model` job downloads it. The run is
green; the artifact name is confirmed in the workflow configuration.
