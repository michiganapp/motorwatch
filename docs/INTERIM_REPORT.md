<div class="cover" markdown="1">

# MotorWatch

## Interim Project Report

### Predictive maintenance on engine sensor data: data registration, exploratory analysis, preparation and model experimentation

**Learner:** Rajeesh Vengilatt

**Programme / cohort:** [to be completed]

**Date:** 28 November 2026

**Repository:** https://github.com/michiganapp/motorwatch

**Scope of this report:** data registration → exploratory data analysis → data preparation → model building with experimentation tracking. Test-set evaluation and deployment are reserved for the final report.

</div>

<div class="page-break"></div>

## Executive summary

Unplanned engine failure is expensive for vehicle owners and fleet operators: it
stops work, causes secondary damage and creates safety risk. MotorWatch is a
reproducible pipeline that turns six engine sensors into a condition signal and
sets up the measurement discipline needed for a maintenance decision.

This interim submission covers the four rubric areas up to experimentation
tracking. The official `engine_data.csv` is registered in `data/` and validated
by a script that fails loudly on a missing column or implausible value. The file
contains **19,535 readings**, **12,317 faulty (63.05%)** and **7,218 healthy
(36.95%)**, with no missing values. Exploratory analysis shows that engine speed
is the strongest single signal: fault rate falls from **88.3%** in the lowest RPM
decile to **42.5%** in the highest. Pressures add a weaker signal; temperatures
are almost flat between classes. One coolant temperature of 195.5 °C is flagged
at registration and removed during preparation.

The cleaned data is split 70/15/15 and persisted with per-split SHA-256 hashes;
CI publishes the splits as a workflow artifact for the model job. Three approved
tree ensembles were tuned with a stratified 3-fold grid search on the training
split and ranked on validation ROC-AUC. **Gradient Boosting** was selected
(validation ROC-AUC **0.6982**, PR-AUC **0.7953**), ahead of HistGradientBoosting
(0.6962) and Random Forest (0.6876). At the validation-chosen threshold of
**0.4262** the model reaches recall **0.950**, precision **0.663**, F1 **0.781**
and accuracy **0.665**. Every tuned parameter, fold score and validation metric
is logged to MLflow, and the best model is saved to `models/engine_best.joblib`.

The honest conclusion is that the signal in these six sensors is limited.
Accuracy only three points above the majority-class baseline (63.05%) is not a
deployable detector, and the Brier score of 0.207 shows the probabilities need
calibration before they can drive alerts. This finding is carried into the final
phase: calibrate, evaluate the frozen test split once, and build the Streamlit
prediction page and end-to-end GitHub Actions pipeline.

<div class="page-break"></div>

## Contents

1. Business problem and objectives
2. Data registration
3. Exploratory data analysis
4. Data preparation
5. Model building with experimentation tracking
6. Business implications and recommendations
7. Limitations and risks
8. Conclusion and next steps
9. References
- Appendix A — Reproduction commands
- Appendix B — Full tuning grids and fold scores
- Appendix C — Source code listings
- Appendix D — Rubric traceability

<div class="page-break"></div>

## 1. Business problem and objectives

Vehicle breakdowns and engine failures lead to expensive repairs, operational
downtime and safety risk. The capstone problem statement asks for a machine
learning pipeline that analyses engine sensor data, builds and tunes models, and
automates deployment for proactive failure prevention. The sensors available are
engine RPM, lubricating-oil pressure, fuel pressure, coolant pressure, lubricating-oil
temperature and coolant temperature; the label is `Engine Condition`, where 0
means healthy and 1 means faulty.

A maintenance team needs two things: an indication that a reading looks faulty,
and an understanding of the cost of being wrong in each direction. A missed
failure (false negative) means the engine keeps running toward a breakdown. An
unnecessary inspection (false positive) consumes technician time and, if too
frequent, trains operators to ignore alerts. The operating point is therefore a
business choice, not a purely statistical one.

The interim objective is to build the evidence base for that choice:

- **O1 — Trustworthy data.** Register the dataset once, validate its schema and
  ranges, and record provenance.
- **O2 — Understand the condition signal.** Describe the data and connect sensor
  behaviour to engine condition in business language.
- **O3 — Reproducible preparation.** Clean the data, derive physically meaningful
  features, split without leakage, and persist the splits as a pipeline artifact.
- **O4 — Tuned, tracked model.** Define and tune candidate models, log every
  parameter and metric, and save the best model for the pipeline.

The interim report deliberately stops at experimentation tracking. Test-set
evaluation, calibration for production, alerting and deployment belong to the
final submission.

**Success criteria used here.** All registration checks pass; every rubric
section has a numbered figure or table; the model comparison is reproducible
from a fixed seed; and every reported number can be regenerated by one command.

<div class="page-break"></div>

## 2. Data registration

### 2.1 Methodology

The dataset supplied with the capstone brief is stored once at
`data/engine_data.csv` in the repository. `scripts/register_engine_data.py`
performs a hard validation before any analysis:

1. Load the CSV and normalise whitespace in the column headers.
2. Check that all seven expected columns are present and that names are unique.
3. Check that the six sensors are numeric and that the target is binary 0/1.
4. Check each sensor against plausible operating ranges, allowing at most 0.1% of
   rows to breach a range so that isolated sensor dropouts are flagged rather
   than silently accepted.
5. Check that the faulty rate is plausible (between 20% and 80%).
6. Print the schema and a statistical summary, and write the same record to
   `reports/engine_data_registration.json`.

The script exits with a non-zero status on failure, so CI stops rather than
training on a corrupt or misnamed file.

**Table 1. Registered dataset schema (19,535 rows).**

| Column | Type | Role |
|---|---|---|
| Engine rpm | integer | Sensor — revolutions per minute |
| Lub oil pressure | float | Sensor — lubricating-oil pressure |
| Fuel pressure | float | Sensor — fuel supply pressure |
| Coolant pressure | float | Sensor — coolant pressure |
| lub oil temp | float | Sensor — lubricating-oil temperature (°C) |
| Coolant temp | float | Sensor — coolant temperature (°C) |
| Engine Condition | binary | Target: 0 = healthy, 1 = faulty |

**Table 2. Registration checks and outcomes.**

| Check | Result |
|---|---|
| Dataset present at `data/engine_data.csv` | Pass |
| All seven expected columns present | Pass |
| No duplicate column names | Pass |
| No missing values | Pass |
| Six sensors numeric, target binary | Pass |
| Sensor values within plausible ranges | Pass, one reading flagged |
| Faulty rate between 20% and 80% | Pass |

### 2.2 Data overview

The registered file contains **19,535 readings and 7 columns**. There are
**12,317 faulty readings (63.05%)** and **7,218 healthy readings (36.95%)**, and
**no missing values**. The one outlier is a coolant temperature of **195.53 °C**,
roughly 20 °C above the next highest reading and physically implausible for this
fleet; it is flagged at registration and removed in preparation.

**Table 3. Sensor summary across all 19,535 readings.**

| Sensor | Min | Mean | Max | Std |
|---|---|---|---|---|
| Engine rpm | 61 | 791.24 | 2,239 | 267.61 |
| Lub oil pressure (bar) | 0.00 | 3.30 | 7.27 | 1.02 |
| Fuel pressure (bar) | 0.00 | 6.66 | 21.14 | 2.76 |
| Coolant pressure (bar) | 0.00 | 2.33 | 7.48 | 1.04 |
| Lub oil temp (°C) | 71.32 | 77.64 | 89.58 | 3.11 |
| Coolant temp (°C) | 61.67 | 78.43 | 195.53 | 6.21 |

**Business reading.** The ranges cover both small and large engines, as the
problem statement describes. Because faulty readings are the majority class,
a "always faulty" rule would already be 63.05% accurate while being useless.
Accuracy is therefore rejected as the headline metric in favour of ROC-AUC,
PR-AUC and the precision–recall trade-off.

<div class="page-break"></div>

## 3. Exploratory data analysis

### 3.1 Methodology

The analysis proceeds in three layers. **Univariate** views describe each
variable alone: class balance and sensor distributions. **Bivariate** views
compare sensors with the condition flag. **Multivariate** views use a correlation
matrix and a standardised sensor profile per class. All figures are generated
from the registered CSV at 200 dpi and saved to `reports/figures/`, so the report
and the executed notebook reference the same images.

### 3.2 Univariate analysis

<figure>
<img src="reports/figures/engine_01_class_balance.png" alt="Engine condition balance">
<figcaption><strong>Figure 1.</strong> Engine condition balance. Faulty readings are 63.05% of the sample, so the majority class is not a meaningful baseline.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_02_sensor_distributions.png" alt="Sensor distributions by condition">
<figcaption><strong>Figure 2.</strong> Sensor distributions by condition. The RPM distributions are visibly shifted; pressure and temperature distributions overlap heavily.</figcaption>
</figure>

The RPM distribution is broad and slightly right-skewed, spanning small-engine
and automotive operating speeds. Pressures are roughly bell-shaped and
temperatures are tightly clustered. Only RPM shows a clear visual shift between
classes, which is the first sign that this dataset will support only moderate
detection performance.

### 3.3 Bivariate analysis

<figure>
<img src="reports/figures/engine_03_sensor_by_condition.png" alt="Sensor readings by condition">
<figcaption><strong>Figure 3.</strong> Sensor readings by condition. Median RPM is 690 for faulty engines versus 843 for healthy ones; median fuel pressure is 6.42 versus 5.82 bar.</figcaption>
</figure>

Two bivariate patterns stand out. First, faulty readings concentrate at lower
engine speeds: faulty engines have a mean RPM of **736** versus **885** for
healthy ones. Second, faulty engines run at slightly higher fuel pressure
(**6.90** versus **6.24** bar) and lubricating-oil pressure (**3.35** versus
**3.22** bar). Temperature differences are small: mean coolant temperature is
78.20 °C for faulty and 78.80 °C for healthy engines, less than one degree
apart. In RPM deciles, the fault rate falls monotonically from **88.3%** in the
lowest band (61–489 rpm) to **42.5%** in the highest (1,165–2,239 rpm), with a
small plateau around 990–1,164 rpm.

### 3.4 Multivariate analysis

<figure>
<img src="reports/figures/engine_04_correlation_heatmap.png" alt="Correlation matrix of sensors and condition">
<figcaption><strong>Figure 4.</strong> Correlation matrix of the six sensors and engine condition. RPM has the largest association with condition (−0.27); no other sensor exceeds ±0.12.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_05_condition_profile.png" alt="Standardised sensor profile by condition">
<figcaption><strong>Figure 5.</strong> Standardised sensor profile by condition. The faulty profile is shifted toward low RPM and moderately higher fuel and oil pressures; temperatures are close to zero.</figcaption>
</figure>

Individually the sensors are weak: RPM correlates −0.268 with condition, fuel
pressure +0.116, lubricating-oil temperature −0.094, oil pressure +0.061,
coolant temperature −0.048 and coolant pressure −0.024. The signal is therefore
in the combination, which justifies a multivariate model plus derived physical
ratios. It also sets a realistic expectation: no single sensor is a reliable
rule, and even the full set leaves substantial unexplained variation.

### 3.5 Insights and business implications

1. **The class balance inverts the usual maintenance intuition.** Faulty readings
   are the majority (63%), so accuracy rewards the trivial "always faulty" rule.
   Ranking quality and the precision–recall trade-off must lead the evaluation.
2. **Low RPM is the clearest risk marker.** The bottom RPM decile fails at 88.3%,
   more than twice the top decile's 42.5%. Engines running consistently at low
   speed deserve priority inspection, even though a single low-RPM reading is not
   enough to act on.
3. **Pressure signals are weak but consistent.** Faulty engines run at slightly
   higher fuel and oil pressures. These features help the multivariate model but
   should not be used as standalone thresholds.
4. **Temperatures barely separate the classes.** With medians within one degree,
   a temperature-only alerting rule would produce mostly false alarms. The data
   does not support the common assumption that faulty engines are simply hotter.
5. **There is no time dimension.** The file has no timestamp and no engine
   identifier. It supports detection — "does this reading look faulty?" — but not
   lead time. Any claim to predict failure hours ahead would be unsupported and
   is deferred to the final phase.

<div class="page-break"></div>

## 4. Data preparation

### 4.1 Methodology

`scripts/prepare_engine_data.py` loads the registered CSV, removes the single
implausible coolant reading, derives four ratio features, and creates a
stratified 70/15/15 split with seed 42. Stratification preserves the 63% faulty
rate in every split. The three CSVs and a manifest are written to
`data/processed/engine/`. The manifest records row counts, faulty counts and a
SHA-256 hash of the sensor-and-target rows for each split; the hash lets the
final evaluation prove the test set was not altered.

A leakage guard in `src/engine/features.py` fails the build if the target reaches
the feature matrix or if any engineered column is non-finite.

### 4.2 Cleaning decisions

**Table 4. Column treatment.**

| Column / group | Treatment | Reason |
|---|---|---|
| Coolant temp > 120 °C | One row removed | Physically implausible sensor reading |
| Exact duplicates | Checked; none found | Avoid duplicate weight in training |
| Six raw sensors | Kept | Direct measurements available at inference |
| Engine Condition | Target | Never a feature |
| Ratio features | Added | Encode physically meaningful relationships |

**Table 5. Engineered features.**

| Feature | Formula | Physical meaning |
|---|---|---|
| temp_diff | Coolant temp − lub oil temp | Thermal gap between coolant and oil |
| fuel_coolant_ratio | Fuel pressure / coolant pressure | Fuel-to-coolant pressure balance |
| oil_fuel_ratio | Lub oil pressure / fuel pressure | Lubrication-to-fuel pressure balance |
| rpm_per_oil_pressure | Engine rpm / lub oil pressure | Speed sustained per unit of oil pressure |

Divisors are clipped at 0.01 so a zero pressure cannot produce an infinite
value; the registered data contains no zero pressures in any case.

### 4.3 Splits and workflow artifact

**Table 6. Persisted splits.**

| Split | Rows | Share | Faulty | Faulty rate | SHA-256 (prefix) |
|---|---|---|---|---|---|
| Train | 13,673 | 70% | 8,621 | 63.0% | see `split_manifest.json` |
| Validation | 2,930 | 15% | 1,847 | 63.0% | see `split_manifest.json` |
| Test | 2,931 | 15% | 1,848 | 63.0% | see `split_manifest.json` |

In CI, the `data` job runs registration, EDA and preparation and uploads the
three split CSVs plus `split_manifest.json` as the `motorwatch-engine-splits`
workflow artifact. The `model` job downloads that artifact, tunes the model and
uploads `models/engine_best.joblib` and `reports/engine_metrics.json` as
`motorwatch-engine-model`. This is the "workflow artifact" hand-off required by
the rubric; locally the same files are read from `data/processed/engine/`.

**Why three splits, not two.** The rubric asks for train and test. A validation
split is added so that model and threshold choices never touch the test set. The
test split is scored once, in the final phase. This is a stronger version of the
requirement, not a departure from it.

<div class="page-break"></div>

## 5. Model building with experimentation tracking

### 5.1 Methodology

The model job reloads train and validation from the persisted artifact and builds
the 10-feature matrix described above. Three tree ensembles from the approved
list are tuned with `GridSearchCV`:

- **Random Forest** — bagging, robust to scaling, good baseline.
- **Gradient Boosting** — classical boosted trees, strong on small tabular data.
- **HistGradientBoosting** — histogram-based boosting, fast and handles
  non-linearities with less tuning.

Each search uses stratified 3-fold cross-validation on the training split and
selects by **ROC-AUC**. ROC-AUC is chosen rather than PR-AUC because the classes
are not severely imbalanced (63%/37%), so the rank-based metric is stable while
PR-AUC would be dominated by prevalence. The best configuration per family is
refitted on the full training split and scored once on validation. The overall
winner is chosen by validation ROC-AUC, then saved with joblib. Every tuned
parameter, fold score and validation metric is written to MLflow.

**Table 7. Tuning grids.**

| Model | Parameters searched | Values | Candidates |
|---|---|---|---|
| Random Forest | n_estimators, max_depth, min_samples_leaf | 200/400; None/12; 1/2 | 8 |
| Gradient Boosting | n_estimators, learning_rate, max_depth | 150/300; 0.03/0.08; 2/3 | 8 |
| HistGradientBoosting | learning_rate, max_iter, max_leaf_nodes | 0.03/0.08; 200/400; 15/31 | 8 |

### 5.2 Cross-validation and validation results

**Table 8. Tuned results (3-fold CV on train; single pass on validation).**

| Model | Candidates | CV ROC-AUC | CV std | Validation ROC-AUC | Validation F1 |
|---|---|---|---|---|---|
| **Gradient Boosting** | 8 | **0.7021** | 0.0039 | **0.6982** | **0.7669** |
| HistGradientBoosting | 8 | 0.7001 | 0.0044 | 0.6962 | 0.6849 |
| Random Forest | 8 | 0.6948 | 0.0050 | 0.6876 | 0.7144 |

<figure>
<img src="reports/figures/engine_06_model_comparison.png" alt="Tuned model comparison">
<figcaption><strong>Figure 6.</strong> Cross-validated and validation ROC-AUC for the three tuned families. The models are within 0.015 of one another; Gradient Boosting leads on both measures.</figcaption>
</figure>

The cross-validation and validation rankings agree: Gradient Boosting leads on
both, but the gap to HistGradientBoosting is only **0.002 ROC-AUC** on validation
and **0.002** in cross-validation, well inside the fold variation (standard
deviations of 0.004–0.005). This is reported rather than hidden: the three
families are effectively tied, and the choice of Gradient Boosting is a stable
but not decisive one.

**Table 9. Selected configurations.**

| Model | Selected parameters |
|---|---|
| Gradient Boosting | learning_rate 0.03, max_depth 2, n_estimators 300 |
| HistGradientBoosting | learning_rate 0.03, max_iter 200, max_leaf_nodes 15 |
| Random Forest | max_depth 12, min_samples_leaf 1, n_estimators 400 |

### 5.3 Validation performance of the selected model

<figure>
<img src="reports/figures/engine_07_roc_curve.png" alt="ROC curve">
<figcaption><strong>Figure 7.</strong> ROC curve for the tuned Gradient Boosting model on validation (AUC = 0.698). The dashed line is chance.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_08_pr_curve.png" alt="Precision–recall curve">
<figcaption><strong>Figure 8.</strong> Precision–recall curve on validation (AP = 0.7953). The dashed line is the 63% prevalence baseline.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_09_confusion.png" alt="Confusion matrix">
<figcaption><strong>Figure 9.</strong> Confusion matrix at the validation-chosen threshold of 0.4262. The model favours recall over precision at this point.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_10_calibration.png" alt="Calibration on validation">
<figcaption><strong>Figure 10.</strong> Calibration on validation (Brier = 0.207). Predicted probabilities are compressed toward the base rate and need calibration before they can drive an alerting policy.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_11_importance.png" alt="Permutation importance">
<figcaption><strong>Figure 11.</strong> Permutation importance on validation. Engine RPM dominates, followed by fuel pressure and the oil-pressure ratio; temperatures contribute little.</figcaption>
</figure>

**Table 10. Selected model on the validation split (threshold 0.4262).**

| Metric | Value |
|---|---|
| Accuracy | 0.6645 |
| Precision | 0.6633 |
| Recall | 0.9502 |
| F1 | 0.7812 |
| ROC-AUC | 0.6982 |
| PR-AUC | 0.7953 |
| Brier | 0.2070 |
| Confusion matrix | TN 192 · FP 891 · FN 92 · TP 1,755 |
| Faulty rate (baseline accuracy) | 0.6305 |

The threshold is the value that maximises F1 on validation. It produces a
high-recall policy: 1,755 of 1,847 faulty readings are flagged, but 891 healthy
readings are flagged too. This is a deliberate demonstration of the trade-off,
not a recommended operating point. The final phase will calibrate the model and
present the full precision–recall–cost curve so the business can choose a point.

### 5.4 Experiment tracking evidence

Each tuning run is recorded in the local MLflow store (`mlflow.db`, SQLite).

**Table 11. MLflow evidence for the interim runs.**

| Item | Value |
|---|---|
| Experiment | motorwatch-detection |
| Notebook run (latest) | ID in `reports/engine_metrics.json` |
| Logged parameters | `best_*` estimator parameters, selected_model, features, threshold, cv_folds, candidates |
| Logged metrics | validation_roc_auc, validation_pr_auc, validation_f1, validation_accuracy, validation_brier |
| Artefacts | `models/engine_best.joblib`, Figures 6–11, `tuning_comparison.json` |
| Reproducibility | Seed 42, fixed grids, fixed 70/15/15 split hashes |

The notebook reproduces the tracking step and prints a table of recent runs, so
a reviewer can confirm that parameters and metrics are stored rather than
hard-coded in the report. The full parameter grids and per-fold scores are in
Appendix B.

<div class="page-break"></div>

## 6. Business implications and recommendations

1. **Do not deploy on accuracy.** At 63% faulty readings, "always faulty" scores
   63%. The selected model scores 66.5% — a real but small improvement. Report
   ROC-AUC and the precision–recall trade-off instead.
2. **Treat low RPM as a risk marker, not a verdict.** The bottom RPM decile fails
   88% of the time, but the top decile still fails 43% of the time. Low RPM should
   prioritise inspection, not automatically trigger a stop.
3. **Do not build temperature-only alerts.** Oil and coolant temperatures differ
   by less than one degree between classes. A temperature threshold would mostly
   generate false alarms.
4. **Choose the operating point from cost, not from F1.** The validation threshold
   0.4262 flags 95% of faulty readings but also 82% of healthy ones. If an
   inspection is cheap relative to a breakdown this may be acceptable; otherwise
   a higher threshold is needed. The final report will quantify this trade-off.
5. **Invest in better evidence, not just more tuning.** The three model families
   are separated by less than 0.02 ROC-AUC. Additional tuning on the same six
   sensors is unlikely to transform performance; service history, load cycles or
   a time dimension would be more valuable.
6. **Keep the model as a decision aid.** With moderate ranking quality and poor
   probability calibration, the output should support a technician's decision,
   not autonomously control equipment.

<div class="page-break"></div>

## 7. Limitations and risks

1. **Weak signal in the supplied sensors.** The best validation ROC-AUC is 0.698;
   most of the variation in condition is not explained by the six sensors.
2. **Poor probability calibration.** Brier score is 0.207, only modestly better
   than predicting the base rate (0.233). Thresholds based on raw probabilities
   would be unreliable.
3. **No time dimension.** There is no timestamp and no engine identifier. This
   phase cannot support a lead-time or remaining-useful-life claim.
4. **Label semantics assumed from the brief.** The problem statement describes
   1 = faulty and 0 = healthy; no additional label documentation was supplied.
   A reversed mapping would invert the business interpretation.
5. **Single dataset and single split.** The stratified split prevents leakage
   but cannot test transportability to another fleet or another engine type.
6. **Class weighting only.** Random Forest, HistGradientBoosting and Gradient
   Boosting use their default or balanced settings; resampling strategies were
   not explored in this phase.
7. **Test set not yet scored.** By design. Any test number in this report would
   be a leakage of the final evaluation.

<div class="page-break"></div>

## 8. Conclusion and next steps

The interim pipeline meets the four rubric areas end to end. Data is registered
and validated from a single canonical path; exploratory analysis identifies low
RPM as the main risk marker and shows that temperatures carry little signal;
preparation is reproducible and published as a workflow artifact; and three
models are tuned, tracked and compared with a saved winner.

The honest conclusion is that the model is only moderately informative on this
dataset. The correct next step is not more tuning on the same rows but a better
evidence design. The final phase will:

1. Calibrate the selected model and present a cost-aware operating point.
2. Evaluate once on the held-out test split and report the confusion matrix and
   per-class metrics.
3. Add explanation output so a technician can see which sensors drove a reading.
4. Build the Streamlit prediction page that loads the committed model from the
   repository and accepts six sensor inputs.
5. Add the end-to-end GitHub Actions pipeline, including automatic commit-back,
   and deploy the app for reviewer access.

<div class="page-break"></div>

## 9. References

1. Capstone Project 3 — Predictive Maintenance, problem statement and interim
   submission brief (supplied course documents).
2. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
3. Friedman, J. H. (2001). Greedy function approximation: a gradient boosting
   machine. *Annals of Statistics*, 29(5), 1189–1232.
4. Saito, T. & Rehmsmeier, M. (2015). The precision–recall plot is more
   informative than the ROC plot when evaluating binary classifiers on
   imbalanced datasets. *PLOS ONE*, 10(3), e0118432.
5. Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python.
   *Journal of Machine Learning Research*, 12, 2825–2830.
6. Brier, G. W. (1950). Verification of forecasts expressed in terms of
   probability. *Monthly Weather Review*, 78(1), 1–3.
7. MLflow (2026). *MLflow documentation*. https://mlflow.org/docs/latest/
8. Streamlit (2026). *Streamlit documentation*. https://docs.streamlit.io/

<div class="page-break"></div>

## Appendix A — Reproduction commands

```bash
# 1. Environment
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Data registration, EDA and preparation
.venv/bin/python scripts/register_engine_data.py
.venv/bin/python scripts/engine_eda.py
.venv/bin/python scripts/prepare_engine_data.py

# 3. Tuning and experiment tracking
.venv/bin/python scripts/tune_engine_models.py

# 4. Executed notebook evidence (writes .ipynb and .html)
.venv/bin/python scripts/build_interim_notebook.py

# 5. Tests and lint
.venv/bin/pytest -q
.venv/bin/ruff check .
```

The notebook is executed end to end before HTML export; a cell error stops the
build. The same commands run in CI, where the split files are passed between
jobs as an artifact.

## Appendix B — Full tuning grids and fold scores

**Table B1. Every candidate family and its selected fold scores.** Each family
searched eight combinations; the table lists the selected configuration and its
three cross-validation folds (ROC-AUC).

| Model | Selected parameters | Fold 1 | Fold 2 | Fold 3 | Mean | Std |
|---|---|---|---|---|---|---|
| Random Forest | max_depth 12, min_samples_leaf 1, n_estimators 400 | 0.6954 | 0.6884 | 0.7005 | 0.6948 | 0.0050 |
| Gradient Boosting | learning_rate 0.03, max_depth 2, n_estimators 300 | 0.6970 | 0.7032 | 0.7062 | 0.7021 | 0.0039 |
| HistGradientBoosting | learning_rate 0.03, max_iter 200, max_leaf_nodes 15 | 0.6951 | 0.6993 | 0.7058 | 0.7001 | 0.0044 |

**Table B2. Grid definitions.**

| Model | Grid |
|---|---|
| Random Forest | n_estimators ∈ {200, 400}; max_depth ∈ {None, 12}; min_samples_leaf ∈ {1, 2} |
| Gradient Boosting | n_estimators ∈ {150, 300}; learning_rate ∈ {0.03, 0.08}; max_depth ∈ {2, 3} |
| HistGradientBoosting | learning_rate ∈ {0.03, 0.08}; max_iter ∈ {200, 400}; max_leaf_nodes ∈ {15, 31} |

All searches use `StratifiedKFold(3, shuffle=True, random_state=42)` and
`scoring="roc_auc"`. Random Forest and HistGradientBoosting use class weights;
Gradient Boosting uses the default.

## Appendix C — Source code listings

The full pipeline lives in the repository. The three files that carry the
rubric evidence are listed below.

### C.1 Data registration (`scripts/register_engine_data.py`)

```python
__CODE_REGISTER__
```

### C.2 Data preparation (`scripts/prepare_engine_data.py`)

```python
__CODE_PREPARE__
```

### C.3 Tuning (`src/engine/train.py`)

```python
__CODE_TUNING__
```

## Appendix D — Rubric traceability

**Table D1. Where each rubric criterion is evidenced.**

| Criterion | Points | Evidence in this report | Machine evidence |
|---|---|---|---|
| Data registration | 6 | Section 2; Tables 1–3 | `data/engine_data.csv`, `scripts/register_engine_data.py`, `reports/engine_data_registration.json` |
| Exploratory data analysis | 10 | Section 3; Figures 1–5; insights 3.5 | `scripts/engine_eda.py`, `reports/figures/engine_01–05.png`, `reports/engine_eda_summary.json` |
| Data preparation | 10 | Section 4; Tables 4–6 | `scripts/prepare_engine_data.py`, `data/processed/engine/*.csv`, `split_manifest.json`, CI artifact `motorwatch-engine-splits` |
| Model building with tracking | 8 | Section 5; Tables 7–11; Figures 6–11 | `src/engine/train.py`, `scripts/tune_engine_models.py`, `models/engine_best.joblib`, `reports/engine_metrics.json`, MLflow runs |
| Business report quality | 6 | This PDF; numbered pages, figures and tables; code in Appendix C | `notebooks/Raj_MotorWatch_Notebook.html` (executed end to end) |
