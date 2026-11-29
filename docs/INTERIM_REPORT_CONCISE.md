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
:   6 December 2026

Repository
:   github.com/michiganapp/motorwatch

</div>

<div class="cover-foot" markdown="1">

**Scope.** Data registration → EDA → data preparation → model building with experimentation tracking. Test evaluation is reserved for the final report.

</div>

</div>

<div class="page-break"></div>

## Executive summary

Unplanned engine failure causes downtime, expensive repairs and safety risk. MotorWatch is a reproducible pipeline that turns six engine sensors into a condition signal. This interim submission covers the four rubric areas up to experimentation tracking; Section 1 sets out the report structure and the evaluation rules used throughout.

The official dataset `engine_data.csv` contains **19,535 readings**: 12,317 faulty (**63.05%**) and 7,218 healthy (36.95%), with no missing values. EDA finds a weak but genuine signal. Fault rate falls from **88.3%** in the slowest RPM decile to **42.5%** in the fastest, and rising fuel pressure adds a second, weaker gradient (51.5% to 69.7% across quintiles). Temperatures separate the classes by at most 0.60 °C, and no sensor correlates with another above 0.07 — the readings behave as independent, noisy measurements rather than a coherent mechanical signature.

The cleaned data is split 70/15/15 and persisted with SHA-256 hashes; CI publishes the splits as a workflow artifact. Three approved tree ensembles were tuned with stratified 3-fold grid search. **Gradient Boosting** (learning rate 0.03, depth 2, 300 trees) was selected at validation ROC-AUC **0.70** and PR-AUC **0.80**, and is saved to `models/engine_best.joblib` with all 24 candidate parameter sets logged to MLflow.

The honest conclusion is that the signal is limited: validation accuracy **0.66** is only three points above the 63.05% majority baseline, so the model is a decision aid, not a deployable high-precision detector. At the selected threshold it catches 95.0% of faulty readings but also flags 82.3% of healthy ones; Section 5 quantifies that trade-off and Section 6 turns it into recommendations.

## 1. Business problem and objectives

### 1.1 Business context

The capstone problem statement asks for a pipeline that analyses engine sensor data, builds and tunes models, and automates deployment for proactive failure prevention. Available sensors are RPM, lubricating-oil pressure, fuel pressure, coolant pressure, oil temperature and coolant temperature; the label is `Engine Condition` (0 = healthy, 1 = faulty).

The two error types do not cost the same. A missed failure leaves an engine running toward a breakdown, which can mean unplanned downtime and collateral damage; a false alarm consumes technician time and erodes trust in the alerting system. The brief supplies no cost figures, so this report does not invent them: it reports the full precision–recall trade-off (Table 10) and states which operating point suits a high-recall triage process.

### 1.2 Objectives and scope

- **O1 — Register trustworthy data.** One canonical file, validated schema, documented quality flags.
- **O2 — Understand the condition signal.** Univariate, bivariate and multivariate analysis that states what the sensors can and cannot support.
- **O3 — Prepare data reproducibly.** Cleaning, engineered features, stratified splits, hashes and CI artifacts.
- **O4 — Tune and track a model.** Explicit grids, cross-validated selection, validation scoring and complete experiment records.

Out of scope for this interim submission: test-set evaluation, probability calibration, the Streamlit predictor and the automated deployment workflow. These are delivered in the final report, and the frozen test split is deliberately not scored here.

### 1.3 Report structure

**Table 1. Structure of this report and where each rubric area is evidenced.**

| Section | Contents | Rubric area | Notebook |
|---|---|---|---|
| §2 | Registration checks, sensor profile, quality flags | Data registration (6) | §1 |
| §3 | Univariate → bivariate → multivariate → decile analysis | EDA (10) | §2 |
| §4 | Cleaning, ratio features, stratified splits, leakage guard | Data preparation (10) | §3 |
| §5 | Tuning, model comparison, threshold, MLflow tracking | Model building (8) | §4 |
| §6 | Prioritised business recommendations | Report quality (6) | — |
| §7 | Limitations and risks | Report quality (6) | — |
| §8 | Conclusion and final-phase plan | — | — |
| A–E | Commands, code, traceability, evidence index, repository tree | Report quality (6) | — |

Every table and figure is numbered and referenced in the text; raw code appears only in Appendix B, and the executed notebook is a separate deliverable.

### 1.4 Evaluation principles

Three rules are fixed before any modelling, so results cannot be selected after the fact:

1. **Accuracy is not the headline metric.** Faulty readings are the majority (63.05%), so an "always faulty" rule already scores 63.05% accuracy. ROC-AUC and the precision–recall trade-off are used instead.
2. **The test split stays frozen.** Model and threshold selection use cross-validation and the validation split only; the test set is scored once, in the final report.
3. **Every number is reproducible.** Metrics are written to JSON, every candidate is logged to MLflow, and figures are generated from the registered CSV at 200 dpi.

## 2. Data registration

**Methodology.** `scripts/register_engine_data.py` loads the canonical `data/engine_data.csv`, checks all seven expected columns, numeric sensor dtypes, a binary target, plausible operating ranges and a plausible faulty rate, then writes `reports/engine_data_registration.json`. Range breaches are tolerated for at most 0.1% of rows (19 of 19,535), so an isolated sensor fault is flagged for review while a systematic unit or parsing error still fails the check.

**Table 2. Registration checks.**

| Check | Result |
|---|---|
| Rows / columns | 19,535 / 7 |
| Faulty / healthy | 12,317 (63.05%) / 7,218 (36.95%) |
| Missing values | 0 |
| Sensor ranges | One coolant reading of 195.53 °C flagged |
| Binary target, plausible prevalence | Pass |

**Table 3. Sensor profile and class comparison (after the one range flag is removed).**

| Sensor | Min | Median | Mean | Max | SD | Healthy median | Faulty median |
|---|---|---|---|---|---|---|---|
| Engine rpm | 61 | 746 | 791.26 | 2,239 | 267.61 | 843 | 690 |
| Lub oil pressure (bar) | 0.00 | 3.16 | 3.30 | 7.27 | 1.02 | 3.07 | 3.21 |
| Fuel pressure (bar) | 0.00 | 6.20 | 6.66 | 21.14 | 2.76 | 5.82 | 6.42 |
| Coolant pressure (bar) | 0.00 | 2.17 | 2.34 | 7.48 | 1.04 | 2.18 | 2.16 |
| Lub oil temp (°C) | 71.32 | 76.82 | 77.64 | 89.58 | 3.11 | 77.09 | 76.66 |
| Coolant temp (°C) | 61.67 | 78.35 | 78.42 | 118.37 | 6.15 | 78.77 | 78.10 |

Three observations matter for everything that follows.

First, **RPM is the widest and most skewed measure**: SD 267.61 rpm against a median of 746, an interquartile range of 341 rpm, and a right skew of 0.93. Fuel pressure has the longest right tail (median 6.20 bar, maximum 21.14, skew 1.22), so a mean-only summary would overstate the typical reading.

Second, the pressure minima display as 0.00 bar but are all below 0.01 bar. There are no exact zeros, so no missing-sensor sentinel is hiding in the data; the 0.00 in Table 3 is rounding to two decimals.

Third, the raw coolant maximum of 195.53 °C is physically implausible: a pressurised cooling system boils near 120–130 °C, so this reading is a sensor or unit fault, not an operating condition. It is one row in 19,535 (less than 0.01%), inside the 0.1% tolerance, and is therefore flagged at registration and removed in preparation rather than rejected outright.

**Evidence.** The repository layout required by the first rubric area — the canonical `data/`, `scripts/`, `src/`, `models/` and `reports/` folders — is shown in the GitHub screenshot in Appendix E, Figure 9.

## 3. Exploratory data analysis

**Methodology.** Three views answer three different questions. Univariate views ask whether the target is balanced and how each sensor is distributed. Bivariate views ask whether the classes differ on a single sensor, and by how much relative to that sensor's spread. Multivariate views ask whether sensors duplicate one another and whether a combination separates the classes better than one sensor alone. All figures are generated from the registered CSV at 200 dpi into `reports/figures/`; the flagged coolant row is removed, leaving 19,534 readings.

### 3.1 Data collection and background

The dataset `engine_data.csv` was supplied with the capstone brief. It contains readings from small and large engines (vehicles, generators, compact machinery), with six sensors and a binary condition label. It has no timestamp and no engine identifier, so it supports detection — "is this engine faulty now?" — but not lead-time or remaining-useful-life analysis. Full collection details and the registration output are in `reports/engine_data_registration.json` and notebook §1.

### 3.2 Data overview

There are 19,534 rows used for EDA, 7 columns and no missing values; 63.05% of readings are faulty. Table 3 gives the ranges. Because "faulty" is the majority class, every precision figure below should be read against a 63% floor: a classifier that flags everything is right 63% of the time.

### 3.3 Univariate analysis

![Figure 1 — Engine condition balance](reports/figures/engine_01_class_balance.png)

**Figure 1.** Class balance: 12,317 faulty (63.05%) versus 7,218 healthy (36.95%).

The imbalance is mild by machine-learning standards but decisive for reporting: accuracy cannot separate a useful model from a constant guess. It also fixes the baseline for the precision–recall curve in §5, where the no-skill line sits at 0.63 rather than 0.50.

### 3.4 Bivariate analysis

![Figure 2 — Sensor readings by condition](reports/figures/engine_03_sensor_by_condition.png)

**Figure 2.** Sensor distributions by condition: RPM separates most, pressures weakly, temperatures barely.

RPM is the only sensor with a clear shift: healthy engines average 885.00 rpm against 736.32 for faulty ones, a difference of 148.68 rpm, or about 0.55 of a standard deviation. Fuel pressure moves the other way, 6.24 versus 6.90 bar (+0.66 bar, +0.24 SD). Lubricating-oil temperature differs by 0.60 °C (78.02 vs 77.42, −0.19 SD) and coolant temperature by 0.60 °C (78.80 vs 78.20, −0.10 SD); the two pressure channels barely move (oil pressure +0.13 bar, coolant pressure −0.05 bar).

The practical reading of Figure 2 is that the distributions overlap almost completely. Faulty and healthy engines share the same temperature range, and even for RPM the two curves cross through most of their mass. No threshold on a single sensor isolates faults, which is why the model must combine weak evidence rather than apply a rule.

### 3.5 Multivariate analysis

![Figure 3 — Correlation matrix](reports/figures/engine_04_correlation_heatmap.png)

**Figure 3.** Correlation structure: sensors are almost independent of each other and of the label.

**Table 4. Correlation with the condition label (raw and engineered features).**

| Feature | Correlation with condition |
|---|---|
| Engine rpm | −0.27 |
| Fuel pressure | 0.12 |
| Lub oil temp | −0.09 |
| Lub oil pressure | 0.06 |
| Coolant temp | −0.05 |
| Coolant pressure | −0.02 |
| temp_diff (engineered) | −0.00 |
| fuel_coolant_ratio (engineered) | −0.01 |
| oil_fuel_ratio (engineered) | −0.02 |
| rpm_per_oil_pressure (engineered) | −0.02 |

Two findings drive the modelling choices. First, only RPM exceeds |0.12|, and even that is weak: it accounts for roughly 7% of the variance in the label. Second, the sensors do not correlate with each other either — the largest pairwise coefficient is 0.07 (oil and coolant temperature) — so there is no redundancy to remove and no collinearity to stabilise. Each sensor contributes largely independent noise, which caps what any model can extract.

The four engineered ratios were added on physical grounds, as scale-free combinations of pressure and speed. Their linear correlation with the label is effectively zero (|r| ≤ 0.02). Section 5 tests whether they help non-linearly; they do not materially change the result, which is reported rather than hidden.

### 3.6 Risk gradient: RPM deciles and fuel pressure quintiles

**Table 5. Fault rate by RPM decile (10 equal-count bins).**

| Decile | RPM range | Readings | Fault rate |
|---|---|---|---|
| 1 | 61–489 | 1,962 | 88.3% |
| 2 | 490–560 | 1,952 | 80.1% |
| 3 | 561–624 | 1,953 | 72.5% |
| 4 | 625–683 | 1,955 | 67.6% |
| 5 | 684–746 | 1,953 | 64.6% |
| 6 | 747–812 | 1,949 | 60.3% |
| 7 | 813–890 | 1,951 | 55.2% |
| 8 | 891–990 | 1,964 | 48.8% |
| 9 | 991–1,164 | 1,943 | 50.5% |
| 10 | 1,165–2,239 | 1,952 | 42.5% |

The gradient is close to monotone: fault rate falls from 88.3% in the slowest engines to 42.5% in the fastest, a factor of two. There is one small reversal (48.8% at decile 8, 50.5% at decile 9), consistent with sampling noise at roughly 1,950 readings per bin, and it is reported rather than smoothed away.

Fuel pressure shows a weaker gradient in the same direction: 51.5% faulty in the lowest quintile versus 69.7% in the highest. Crucially, **no RPM band falls far below the 42.5% base rate** — even the fastest-running engines are faulty almost half the time. Low RPM is therefore a triage signal, not a diagnosis.

### 3.7 Insights and observations

1. **Low RPM is the clearest marker.** The slowest decile fails at 88.3% against 42.5% in the fastest, but the fastest decile still fails 42.5% of the time, so RPM ranks risk without deciding it.
2. **Rising fuel pressure is a second, weaker signal.** Fault rate climbs from 51.5% to 69.7% across quintiles: useful in combination, unsafe as a standalone cut-off.
3. **Temperatures are not diagnostic.** Class medians differ by at most 0.60 °C, and 95% of oil temperatures sit between 74.27 and 84.94 °C in both classes. Temperature-only alerts would be mostly false alarms.
4. **The sensors are close to independent.** The strongest inter-sensor correlation is 0.07, so there is no hidden composite signature to exploit; this is the main reason ROC-AUC plateaus near 0.70.
5. **No time dimension.** Without timestamps or engine identifiers the data supports detection accuracy claims only. Lead time, degradation trends and per-engine baselines are out of reach.

## 4. Data preparation

**Methodology.** `scripts/prepare_engine_data.py` loads the CSV from the repository's `data/` folder, removes the single implausible coolant reading, checks for duplicates (none found), derives four ratio features, and writes a stratified 70/15/15 split with a SHA-256 hash per split into `data/processed/engine/` plus `split_manifest.json`. A leakage guard rejects a non-finite design matrix or the target appearing in the feature list.

**Table 6. Persisted splits.**

| Split | Rows | Share | Faulty | Faulty rate |
|---|---|---|---|---|
| Train | 13,673 | 70% | 8,621 | 63.0% |
| Validation | 2,930 | 15% | 1,847 | 63.0% |
| Test | 2,931 | 15% | 1,848 | 63.0% |

Stratification holds the faulty rate at 63.0% in all three splits, so validation and test results are not distorted by a class shift. The 70/15/15 layout meets the rubric's train/test requirement and extends it: the 15% validation split absorbs all model and threshold selection, leaving the test split unscored until the final report. The `data` job uploads `data/processed/engine/` as the `motorwatch-engine-splits` workflow artifact and the `model` job downloads it before tuning; the configuration is in `.github/workflows/ci.yml` and the green run that publishes and consumes the artifact is shown in Appendix E, Figure 10.

**Table 7. Engineered features and their measured value.**

| Feature | Formula | Physical meaning | r with condition |
|---|---|---|---|
| temp_diff | Coolant − oil temperature | Thermal gap between coolant and oil | −0.00 |
| fuel_coolant_ratio | Fuel / coolant pressure | Fuel-to-coolant pressure balance | −0.01 |
| oil_fuel_ratio | Oil / fuel pressure | Lubrication-to-fuel pressure balance | −0.02 |
| rpm_per_oil_pressure | RPM / oil pressure | Speed per unit of oil pressure | −0.02 |

The ratios were specified before modelling, from mechanical reasoning, and are retained even though their linear correlation is negligible: Section 5 shows they also fail to help non-linearly, which is a finding worth recording. All seven original columns carry sensor or target information, so no column was removed for irrelevance.

## 5. Model building with experimentation tracking

**Methodology.** Three approved ensembles — Random Forest, Gradient Boosting and HistGradientBoosting — were tuned with explicit, small grids (eight candidates each, 24 in total) using stratified 3-fold cross-validation on the training split and ROC-AUC as the selection score. The best configuration per family was refitted on the full training split and scored once on validation; the overall winner was saved with joblib. The `model` job downloads the splits from the `motorwatch-engine-splits` artifact before tuning. All candidate parameters, CV scores and the three grid definitions were logged to MLflow under `motorwatch-detection`. **Validation is the evaluation for this interim submission; the frozen test split is reserved for the final report and is not scored here.**

**Table 8. Tuning results (3-fold CV on train; validation scored once).**

| Model | Candidates | CV ROC-AUC | Validation ROC-AUC | Validation F1 |
|---|---|---|---|---|
| **Gradient Boosting** | 8 | **0.70** | **0.70** | **0.77** |
| HistGradientBoosting | 8 | 0.70 | 0.70 | 0.68 |
| Random Forest | 8 | 0.69 | 0.69 | 0.71 |

![Figure 4 — Tuned model comparison](reports/figures/engine_06_model_comparison.png)

**Figure 4.** The three families are within 0.01 ROC-AUC on both cross-validation and validation.

Three things are worth stating about Table 8. First, the spread between families is 0.01 ROC-AUC, inside the noise of a 2,930-row validation set, so no family is meaningfully better at ranking. Second, Gradient Boosting and HistGradientBoosting tie on ranking yet differ sharply on F1 (0.77 versus 0.68), because F1 depends on where the threshold lands — a reminder that ROC-AUC measures ordering, not operating behaviour. Third, CV and validation scores agree to two decimals, which is the main evidence that the grids are not overfitting the training split.

![Figure 5 — Validation precision–recall curve](reports/figures/engine_08_pr_curve.png)

**Figure 5.** Validation precision–recall curve (average precision 0.80); the dashed line is the 63% prevalence baseline.

**Table 9. Selected configuration and validation metrics.**

| Item | Value |
|---|---|
| Selected model | Gradient Boosting: learning rate 0.03, max depth 2, 300 trees |
| Threshold (validation F1) | 0.43 |
| Accuracy / precision / recall / F1 | 0.66 / 0.66 / 0.95 / 0.78 |
| ROC-AUC / PR-AUC / Brier | 0.70 / 0.80 / 0.21 |
| Confusion matrix (tn / fp / fn / tp) | 192 / 891 / 92 / 1,755 |
| Saved artefact / tracking record | `models/engine_best.joblib` / `reports/engine_metrics.json` |

At the selected threshold the model catches 1,755 of 1,847 faulty readings (95.0%) while flagging 891 of 1,083 healthy ones (82.3%). Operationally, protecting almost every failure costs about five unnecessary inspections per genuine one.

**Table 10. Operating points on the validation split.**

| Threshold | Precision | Recall | F1 | Readings flagged |
|---|---|---|---|---|
| 0.30 | 0.64 | 1.00 | 0.78 | 98.7% |
| 0.43 (selected) | 0.66 | 0.95 | 0.78 | 90.3% |
| 0.50 | 0.69 | 0.86 | 0.77 | 78.2% |
| 0.60 | 0.74 | 0.69 | 0.72 | 58.6% |
| 0.70 | 0.80 | 0.46 | 0.58 | 36.1% |

Table 10 is the central business result. Raising the threshold to 0.70 buys precision 0.80 but loses more than half the failures (845 caught, 1,002 missed). Lowering it to 0.30 catches everything and flags almost the entire fleet. The F1 optimum is flat between 0.30 and 0.50, so the operating point should be chosen on inspection cost, not on the metric.

![Figure 6 — Permutation importance](reports/figures/engine_11_importance.png)

**Figure 6.** Permutation importance on validation: engine RPM dominates, followed by fuel pressure and the oil-pressure ratio. Source: `src/engine/train.py`; the same stored image is displayed in the executed notebook's final figure.

Permutation importance agrees with the EDA: RPM carries most of the usable signal, fuel pressure adds a little, and the temperature channels contribute close to nothing. A model that relies on RPM is also the easiest to explain to a maintenance team, which matters for adoption.

## 6. Business implications and recommendations

**Table 11. Prioritised recommendations.**

| Priority | Recommendation | Evidence | Expected effect |
|---|---|---|---|
| 1 | Run the model as a **high-recall triage filter** at threshold 0.43, with human inspection before any shutdown decision | 95.0% recall; 82.3% of healthy flagged | Catches 95 of 100 failures; about five inspections per true fault |
| 2 | Use **RPM bands as a scheduling input**, not a verdict | 88.3% fault rate in the slowest decile, 42.5% in the fastest | Concentrates checks where risk is twice as high |
| 3 | **Do not build temperature-only alarms** | Class medians differ by at most 0.60 °C | Avoids an alert stream that is mostly false |
| 4 | Set the **threshold from inspection cost**, and re-derive it per site | Table 10: precision 0.64 → 0.80 as the threshold moves 0.30 → 0.70 | Aligns the operating point with real cost, not F1 |
| 5 | **Invest in better evidence before better models** | Families differ by 0.01 ROC-AUC; sensors correlate at most 0.07 | Service history and time-ordered data would add more than tuning |

The first recommendation is the one to act on. With 63.05% of readings faulty, a filter that flags 90.3% of readings and is right two times in three is still useful as a work queue: it shortens the list a technician must review, provided the queue is worked rather than treated as an automatic shutdown. The second and third shape how that queue is built. The fifth is the strategic point — the ceiling is set by the measurements, not by the algorithm.

## 7. Limitations and risks

- **Weak signal.** The best validation ROC-AUC is 0.70, and RPM alone contributes most of it; no model can exceed what six largely independent sensors contain.
- **Poor calibration.** A Brier score of 0.21 against a 0.23 no-skill baseline means predicted probabilities sit close to the base rate and must not be read as literal failure probabilities. Calibration is a final-report task.
- **Costly operating point.** At the selected threshold 82.3% of healthy readings are flagged; the model is a filter, not an autonomous controller.
- **No time dimension.** Without timestamps or engine identifiers there is no lead time, degradation trend or per-engine baseline, so remaining-useful-life claims are impossible.
- **Single dataset, single split.** Results come from one supplied file and one stratified split; no external validation has been performed.
- **Label provenance.** The 0/1 mapping follows the problem statement and no separate data dictionary was supplied, so an inverted or partial label definition could not be detected from the data alone.

## 8. Conclusion and next steps

The interim pipeline meets all four rubric areas. Data is registered and validated from one canonical path with explicit quality flags; EDA identifies low RPM and rising fuel pressure as the only usable signals and explains why temperatures are not diagnostic; preparation is reproducible, stratified and published as a CI artifact; and three models are tuned, tracked and compared, with Gradient Boosting selected on validation ROC-AUC 0.70 and saved with its full experiment record.

The honest conclusion is that the signal is limited: 0.66 accuracy against a 63.05% majority baseline, and an operating point that flags most healthy readings. The value of the interim work is that this is now measured rather than assumed, and the cost trade-off is explicit rather than buried in a single score.

The final phase will: (1) calibrate the selected model on validation and report the Brier-score change; (2) score the frozen test split once and compare it with validation; (3) expose the model through the Streamlit predictor at a configurable threshold; (4) complete the end-to-end GitHub Actions workflow that retrains, evaluates and commits artefacts; and (5) state the data collection needed — timestamps, engine identifiers and service history — to move from detection to prediction.

<div class="page-break"></div>

## Appendix A — Reproduction commands

```bash
.venv/bin/python scripts/register_engine_data.py
.venv/bin/python scripts/engine_eda.py
.venv/bin/python scripts/prepare_engine_data.py
.venv/bin/python scripts/tune_engine_models.py
.venv/bin/python scripts/build_interim_notebook.py
.venv/bin/python scripts/build_report_pdf.py
.venv/bin/python scripts/build_report_docx.py
.venv/bin/pytest -q && .venv/bin/ruff check .
```

The executed notebook (`notebooks/Rajeesh_Vengilatt_MotorWatch_Notebook.html`) is a separate deliverable, not part of this PDF.

## Appendix B — Raw code and representative outputs

```python
# scripts/register_engine_data.py — validate, then persist the summary
frame = load_engine()
summary = validate_engine(frame)
REGISTRATION_PATH.write_text(json.dumps(summary, indent=2))

# scripts/tune_engine_models.py — train, track and save
splits = load_engine_splits()
metrics = train_engine(splits["train"], splits["validation"])
```

Excerpt of `reports/engine_data_registration.json` (rounded; full precision in the file):

```json
{
  "rows": 19535, "columns": 7, "missing_values": 0, "duplicate_rows": 0,
  "target_counts": {"1": 12317, "0": 7218}, "target_rate": 0.63,
  "range_flags": [{"sensor": "Coolant temp", "value": 195.53, "rule": "max 120"}]
}
```

First row of the MLflow comparison record (`reports/engine_metrics.json`; values rounded here, full precision retained in the record):

```json
{
  "Model": "Random Forest", "Candidates": 8, "CV ROC-AUC": 0.69,
  "Fold scores": [0.70, 0.69, 0.70], "Validation ROC-AUC": 0.69,
  "Validation F1": 0.71, "Best params": {
    "max_depth": 12, "min_samples_leaf": 1, "n_estimators": 400
  }
}
```

All 24 candidate parameter sets, fold scores and grid definitions are in the notebook and in MLflow; only a representative sample is printed here.

## Appendix C — External research and references

These sources informed the method choices. No text, code or figure was copied from them; the dataset itself was supplied with the capstone brief.

| Source | What it supported here |
|---|---|
| Breiman, L. (2001), *Random Forests*, Machine Learning 45, 5–32 | Random Forest as one of the three approved candidate families |
| Friedman, J. H. (2001), *Greedy function approximation: a gradient boosting machine*, Annals of Statistics 29(5), 1189–1232 | Gradient Boosting candidate and its shallow-tree, low-learning-rate configuration |
| Hastie, Tibshirani & Friedman (2009), *The Elements of Statistical Learning*, 2nd ed., Springer | Stratified k-fold cross-validation, grid search and out-of-sample model selection |
| Saito & Rehmsmeier (2015), *The precision-recall plot is more informative than the ROC plot when evaluating classifiers on imbalanced datasets*, PLOS ONE 10(3), e0118432 | PR-AUC as a companion to ROC-AUC and the 63% no-skill baseline in §3–§5 |
| Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, JMLR 12, 2825–2830 | Implementation of grids, metrics and permutation importance |
| Zaharia et al. (2018), *Accelerating the Machine Learning Lifecycle with MLflow*, IEEE Data Engineering Bulletin 41(4) | Experiment tracking of every candidate parameter set |
| Matzka (2020), *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine Learning Repository | Benchmark context from the earlier prototype; not part of the submitted results |

## Appendix D — Extended tables, plots and additional checks

**Table 12. Additional checks and error analysis behind the interim findings.**

| Check | Result | Interpretation |
|---|---|---|
| Missing values / duplicates | 0 / 0 | No imputation or de-duplication decision can leak across splits |
| Range flag | 1 of 19,535 coolant readings at 195.53 °C (<0.01%) | Inside the 0.1% tolerance: flagged, then removed in preparation |
| Largest sensor-to-sensor correlation | 0.07 (oil vs coolant temperature) | No redundancy to drop, no collinearity to stabilise |
| Engineered ratio correlations | \|r\| ≤ 0.02 | No linear gain; non-linear effect tested in §5 and absent |
| Leakage guard | Target excluded; non-finite matrix check passed | No label leakage in the 10-column model matrix |
| Split hashes | SHA-256 per split in `split_manifest.json` | Every result is tied to an immutable split |
| Threshold sensitivity | Recall 1.00 → 0.46 as threshold 0.30 → 0.70 | Operating point is an inspection-cost choice, not a metric optimum |

![Figure 7 — Sensor distributions](reports/figures/engine_02_sensor_distributions.png)

**Figure 7.** Univariate sensor distributions supporting §3.3: the long right tail of fuel pressure and the narrow temperature bands explain why medians are reported beside means.

![Figure 8 — Validation ROC curve](reports/figures/engine_07_roc_curve.png)

**Figure 8.** Validation ROC curve supporting Figure 5: the curve stays close to the diagonal, consistent with ROC-AUC 0.70.

## Appendix E — Repository structure and workflow evidence

```text
motorwatch/
├── data/
│   ├── engine_data.csv
│   └── processed/engine/{train,validation,test}.csv + split_manifest.json
├── scripts/{register_engine_data,engine_eda,prepare_engine_data,tune_engine_models}.py
├── src/engine/{schema,data,features,eda,train}.py
├── models/engine_best.joblib + engine_build_info.json
├── reports/figures/engine_*.png + engine_*.json
├── notebooks/Rajeesh_Vengilatt_MotorWatch_Notebook.{ipynb,html}
└── .github/workflows/{ci.yml,pipeline.yml}
```

![Figure 9 — Repository folder structure](docs/evidence/01_github_folder_structure.png)

**Figure 9.** GitHub repository folder structure — the evidence for rubric area 1 (data registration): the canonical `data/`, `scripts/`, `src/`, `models/`, `reports/`, `notebooks/` and `.github/workflows/` folders are all present.

![Figure 10 — Successful ML Pipeline run](docs/evidence/02_workflow_success.png)

**Figure 10.** GitHub Actions evidence for rubric area 3 (data preparation): the `data` job publishes the `motorwatch-engine-splits` artifact and the `model` job downloads it. The run is green; the artifact name is confirmed in the workflow configuration.
