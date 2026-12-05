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
:   20 December 2026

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

This project delivers an end-to-end predictive-maintenance pipeline on the capstone's official `engine_data.csv`: data registration, EDA, leakage-safe preparation, tuned and tracked models, a reviewer-facing Streamlit predictor, and a GitHub Actions workflow that commits updated artefacts back to main. Section 1 sets out the report structure, the research questions and the evaluation rules before any results are presented.

The dataset has 19,535 readings, six engine sensors and a binary condition label (63.05% faulty). EDA finds a weak but usable signal: fault rate falls from 88.3% in the slowest RPM decile to 42.5% in the fastest, rising fuel pressure moves fault risk from 51.5% to 69.7% across quintiles, and temperatures differ by at most 0.60 °C between classes. No inter-sensor correlation exceeds 0.07, so the sensors behave as independent noisy measurements. Four physical ratio features were derived and a stratified 70/15/15 split was persisted with SHA-256 hashes. Random Forest, Gradient Boosting and HistGradientBoosting were tuned with 3-fold cross-validation; **Gradient Boosting** was selected at validation ROC-AUC 0.70, ahead of the other two by 0.01 or less.

On the frozen test split, scored once after its hash was verified, the model reached **ROC-AUC 0.70**, **PR-AUC 0.80**, **accuracy 0.66**, **precision 0.66**, **recall 0.94** and **F1 0.78**, with 1,745 faulty readings caught and 901 healthy ones flagged. Isotonic calibration fitted on validation did not improve test Brier score (0.21 versus 0.21, against a 0.23 prevalence baseline), so the raw model is reported. The app is live at the URL on the cover and the workflow is green.

The key finding is that six instantaneous sensors do not support a high-precision alarm. The recommendation is to use low RPM and rising fuel pressure as inspection triggers, keep a technician in the loop, and collect service history and time-ordered readings before further tuning.

## 1. Business problem and objectives

### 1.1 Business context and decision

Unplanned engine failure costs money, downtime and potentially safety. The brief asks for a pipeline that analyses engine data, tunes models, automates deployment with GitHub Actions and Streamlit, and supports proactive maintenance. The operational decision is asymmetric: missing a failure risks a breakdown, while a false alarm consumes technician time and erodes trust in alerts. The brief gives no cost figures, so this report does not invent a cost function; it reports the full precision–recall trade-off (Table 14) and states the operating point chosen and why.

### 1.2 Research questions and scope

- **RQ1 — Reproducibility.** Can the data be registered, validated and prepared so a fresh clone produces the same splits (§§2–4)?
- **RQ2 — Auditability.** Can model selection be traced to explicit grids, cross-validation scores and MLflow records (§5)?
- **RQ3 — Serving.** Can the selected model be served through an input-driven app with the same feature pipeline (§6)?
- **RQ4 — Automation.** Can an end-to-end workflow train, evaluate and commit artefacts back to main (§7)?

Lead-time and remaining-useful-life claims are excluded: the data has no timestamps or engine identifiers. Earlier AI4I and simulator work remains in the repository for provenance but is not submitted evidence.

### 1.3 Report structure

**Table 1. Structure of this report and where each rubric area is evidenced.**

| Section | Contents | Rubric area |
|---|---|---|
| §2 | Registration checks, split summary, governance | Data registration (2) |
| §3 | Univariate → bivariate → multivariate → decile analysis | EDA (3) |
| §4 | Cleaning, ratios, stratified splits, leakage guard | Data preparation (4) |
| §5 | Tuning, comparison, tracking | Model building (6) |
| §6 | Streamlit predictor and deployment evidence | Model deployment (12) |
| §7 | `pipeline.yml` steps, artefact hand-off, commit-back | Automated workflow (15) |
| §8 | Frozen test results, confidence intervals, calibration | Output evaluation (8) |
| §9 | Prioritised recommendations | Actionable insights (4) |
| §§10–11 | Limitations, ethics, conclusion and future work | Report quality (6) |
| A–E | Commands, code, traceability, dictionary, model card, evidence | Report quality (6) |

Every table and figure is numbered and discussed in the text; raw code appears only in Appendix B, and the executed notebook is a separate deliverable.

### 1.4 Evaluation principles

Three rules were fixed before test evaluation: accuracy is not the headline metric because "always faulty" already scores 63.05%; all model and threshold choices are made on validation only; and the test split is scored **once**, with its SHA-256 hash checked before and after. The final metrics, figures and run IDs are recorded in JSON rather than hard-coded in this PDF.

## 2. Data Registration and Governance

### Methodology

The canonical file `data/engine_data.csv` is validated by `scripts/register_engine_data.py`, which checks the seven columns, numeric sensors, binary target, plausible operating ranges and prevalence, then writes `reports/engine_data_registration.json`. Range breaches are tolerated for up to 0.1% of rows so isolated sensor faults are flagged, not silently accepted. One coolant reading of 195.53 °C is flagged: a pressurised cooling system boils near 120–130 °C, so this is a sensor or unit fault. It is removed in preparation. The label follows the problem statement (1 = faulty). No personal data is used.

**Table 2. Registration and split summary.**

| Item | Value |
|---|---|
| Rows / columns | 19,535 / 7 |
| Faulty / healthy | 12,317 (63.05%) / 7,218 (36.95%) |
| Missing values / duplicates | 0 / 0 |
| Sensor ranges | One coolant reading of 195.53 °C flagged |
| Train / validation / test rows | 13,673 / 2,930 / 2,931 |
| Faulty rate per split | 63.05% / 63.04% / 63.05% (stratified) |
| Test hash | `ebacbffe3932cde0…` |

The checks establish three things needed downstream. The schema and dtype checks mean the 10-column model matrix can be built without coercion. The zero-missing/zero-duplicate result means no imputation or de-duplication decision can leak information across splits. The class counts make the 63.05% baseline explicit, which determines which metrics are meaningful. The split hash is the audit anchor: `scripts/evaluate_engine_final.py` refuses to score a test set whose hash differs from the manifest, so a changed split cannot silently produce comparable-looking results.

**Evidence.** The repository folder structure required by the first rubric area is shown in Appendix F, Figure 11.

## 3. Exploratory Data Analysis

### Methodology

Univariate, bivariate and multivariate views answer different questions: how the label and each sensor are distributed; how far the classes differ on one sensor relative to its spread; and whether sensor combinations carry signal that single sensors miss. Figures are generated from the registered CSV at 200 dpi into `reports/figures/`; the flagged coolant row is excluded, leaving 19,534 readings.

### 3.1 Data collection and background

The capstone brief supplied `engine_data.csv` for small and large engines (vehicles, generators, compact machinery); it has six sensor readings and a binary condition label, with no timestamps or engine identifiers. Collection and registration details are in notebook §1 and `reports/engine_data_registration.json`. The absence of an identifier is decisive: readings cannot be grouped into engines, so per-engine baselines and lead-time analysis are impossible.

### 3.2 Data overview

The registered file has 19,535 rows, 7 columns and 63.05% faulty readings; see Table 2. After the single range flag is removed, 19,534 readings are used for EDA. Pressure minima are below 0.01 bar rather than exact zeros, so there are no missing-sensor sentinels to encode. RPM is right-skewed (0.93) with a median of 746 and an interquartile range of 341 rpm; fuel pressure has the longest tail (median 6.20 bar, maximum 21.14).

### 3.3 Univariate analysis

![Figure 1 — Engine condition balance](reports/figures/engine_01_class_balance.png)

**Figure 1.** Class balance: 12,317 faulty (63.05%) versus 7,218 healthy (36.95%).

The majority-class problem is visible before any modelling: a constant "faulty" answer scores 63.05% accuracy, so accuracy alone cannot demonstrate value. The no-skill line for precision–recall analysis is therefore 0.63, not 0.50.

### 3.4 Bivariate analysis

![Figure 2 — Sensor readings by condition](reports/figures/engine_03_sensor_by_condition.png)

**Figure 2.** Sensor distributions by condition: a visible RPM shift, weak pressure shifts, and near-identical temperatures.

**Table 3. Sensor means and medians by class.**

| Sensor | Healthy mean | Faulty mean | Difference | Healthy median | Faulty median |
|---|---|---|---|---|---|
| Engine rpm | 885.00 | 736.32 | −148.68 | 843 | 690 |
| Lub oil pressure (bar) | 3.22 | 3.35 | +0.13 | 3.07 | 3.21 |
| Fuel pressure (bar) | 6.24 | 6.90 | +0.66 | 5.82 | 6.42 |
| Coolant pressure (bar) | 2.37 | 2.32 | −0.05 | 2.18 | 2.16 |
| Lub oil temp (°C) | 78.02 | 77.42 | −0.60 | 77.09 | 76.66 |
| Coolant temp (°C) | 78.80 | 78.20 | −0.60 | 78.77 | 78.10 |

RPM is the only sensor with a difference of about half a standard deviation (148.68 rpm on an overall SD of 267.61). Fuel pressure shifts by 0.66 bar, roughly a quarter SD. Temperature differences are 0.60 °C at most, well inside the natural spread (oil-temperature SD 3.11 °C). The box plots overlap heavily for every sensor: there is no single-sensor threshold that isolates faults, so the model must pool weak evidence.

### 3.5 Multivariate analysis

![Figure 3 — Sensor correlation matrix](reports/figures/engine_04_correlation_heatmap.png)

**Figure 3.** Correlation structure: sensors are almost independent of each other and of the label.

**Table 4. Correlation with the condition label.**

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

Only RPM exceeds |0.12|, and even that explains roughly 7% of label variance. More importantly for feature selection, the sensors barely correlate with one another: the largest pairwise coefficient is 0.07 (oil and coolant temperature). There is no redundancy to drop and no collinear structure for a model to exploit, which is why the four engineered ratios also fail to add linear signal. Section 5 confirms they do not change the ranking result.

### 3.6 Risk gradient, insights and observations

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

The gradient halves fault risk from the slowest to the fastest decile, with one small reversal at deciles 8–9 that is consistent with sampling noise at ~1,950 readings per bin. Fuel pressure gives a weaker gradient, 51.5% to 69.7% across quintiles. Even the safest RPM band remains faulty 42.5% of the time, so RPM ranks risk but never rules it out.

1. **Low RPM is the clearest marker** — 88.3% versus 42.5% across deciles — but not a verdict.
2. **Rising fuel pressure is a second, weaker signal**, usable only in combination.
3. **Temperatures are not diagnostic**; class medians differ by at most 0.60 °C.
4. **The sensors are almost independent** (max inter-sensor r = 0.07), which caps ROC-AUC near 0.70.
5. **No time dimension** means no lead time, degradation trend or per-engine baseline.

## 4. Data Preparation

### Methodology

`scripts/prepare_engine_data.py` loads the CSV directly from the repository's `data/` folder, removes the single implausible coolant reading, checks for duplicates (none), derives four ratio features and writes a stratified 70/15/15 split with a SHA-256 hash per split into `data/processed/engine/` plus `split_manifest.json`. A leakage guard rejects a non-finite design matrix or the target in the feature list. CI passes the split directory between jobs as the `motorwatch-engine-splits` artifact.

**Table 6. Persisted splits.**

| Split | Rows | Share | Faulty | Faulty rate |
|---|---|---|---|---|
| Train | 13,673 | 70% | 8,621 | 63.05% |
| Validation | 2,930 | 15% | 1,847 | 63.04% |
| Test | 2,931 | 15% | 1,848 | 63.05% |

Stratification keeps the prevalence stable across splits, so validation and test scores are comparable and not distorted by class shift. The validation split absorbs all model and threshold selection; the test split is opened once, in §8. The recorded test hash is checked again at evaluation time, which makes the "one look" rule enforceable rather than a promise.

**Table 7. Engineered features and measured value.**

| Feature | Formula | Physical meaning | r with condition |
|---|---|---|---|
| temp_diff | Coolant − oil temperature | Thermal gap between coolant and oil | −0.00 |
| fuel_coolant_ratio | Fuel / coolant pressure | Fuel-to-coolant pressure balance | −0.01 |
| oil_fuel_ratio | Oil / fuel pressure | Lubrication-to-fuel pressure balance | −0.02 |
| rpm_per_oil_pressure | RPM / oil pressure | Speed per unit of oil pressure | −0.02 |

The ratios were specified from mechanical reasoning before modelling. Their negligible correlation is retained in the report because it is a real finding: physically plausible features do not automatically add information, and the tuned models confirm no material gain. All seven original columns carry sensor or target information, so no column was dropped for irrelevance.

## 5. Model Building with Experimentation Tracking

### Methodology

Three approved ensembles were tuned with explicit grids (eight candidates each, 24 in total) and stratified 3-fold cross-validation on the training split, selecting by ROC-AUC. The best configuration per family was refitted and scored once on validation; the overall winner was saved with joblib. The `model` job downloads the splits from the `motorwatch-engine-splits` artifact before tuning. All candidate parameters, their CV scores and the three grid definitions were logged to MLflow under `motorwatch-detection`, with the current run ID recorded in `reports/engine_metrics.json`.

**Table 8. Tuning results (3-fold CV on train; validation scored once).**

| Model | Candidates | CV ROC-AUC | Validation ROC-AUC | Validation F1 |
|---|---|---|---|---|
| **Gradient Boosting** | 8 | **0.70** | **0.70** | **0.77** |
| HistGradientBoosting | 8 | 0.70 | 0.70 | 0.68 |
| Random Forest | 8 | 0.69 | 0.69 | 0.71 |

![Figure 4 — Tuned model comparison](reports/figures/engine_06_model_comparison.png)

**Figure 4.** The three families are within 0.01 ROC-AUC on both cross-validation and validation.

The ranking spread of 0.01 is inside the noise of a 2,930-row validation set, so the choice among families is weak evidence. Gradient Boosting and HistGradientBoosting tie on ROC-AUC but differ by 0.09 on F1, because F1 depends on the threshold: ROC-AUC measures ordering, not the operating point. CV and validation scores agree to two decimals, which is the strongest evidence that the small grids did not overfit.

**Table 9. Selected configuration.**

| Item | Value |
|---|---|
| Hyperparameters | learning_rate 0.03, max_depth 2, n_estimators 300 |
| Features / validation threshold | 6 sensors + 4 ratios / 0.43 |
| Saved artefact / tracking record | `models/engine_best.joblib` / `reports/engine_metrics.json` |

A shallow depth of 2 and a low learning rate indicate that the model extracts most of its gain from simple, additive effects — consistent with EDA, where RPM dominates and interactions are weak.

## 6. Model Deployment

### Methodology

The Streamlit predictor (`pages/1_Predict.py`) loads the committed model by a repository-relative path, collects six numeric sensor inputs into a single-row `pandas.DataFrame`, applies the same `add_engine_features` transformation used in training, and shows the predicted class, probability and a plain-language recommendation. `requirements.txt` pins every dependency, and `app.py` links to the predictor while retaining the operations console as secondary evidence.

**Streamlit Community Cloud is the deployment target required by the rubric.** GitHub Codespaces is only a development/viva environment: its forwarded URL is temporary and access-controlled, so it cannot satisfy the "link + screenshot" criterion. Hugging Face is not used. The deployed URL is on the cover; the live check in `docs/evidence/03_streamlit_prediction.png` shows a sample reading classified **Faulty** at p = 0.64 against the 0.43 threshold, matching the model's validation behaviour.

**Table 10. Deployment checklist.**

| Requirement | State |
|---|---|
| Model loaded from repository path | Implemented (`models/engine_best.joblib`) |
| Inputs collected into a DataFrame | Implemented; six numeric inputs |
| Same feature pipeline as training | Implemented (`add_engine_features`) |
| Probability and recommendation shown | Implemented |
| `requirements.txt` committed | Yes, pinned versions |
| Community Cloud URL and screenshot | Deployed; URL on cover, screenshot in `docs/evidence/` |

The app is a reviewer-facing demonstration, not a production control surface: it accepts instantaneous readings and returns a triage recommendation. It does not accept service history, timestamps or engine identifiers, so it cannot estimate lead time. A threshold control is planned so reviewers can see the cost trade-off in Table 14 rather than a single fixed decision.

## 7. Automated GitHub Actions Workflow

### Methodology

`.github/workflows/pipeline.yml` declares `permissions: contents: write` and runs each ML step in order. The splits are handed to the model job as an artifact, and updated artefacts are committed back to main with `[skip ci]` to avoid a loop. A `concurrency` group and `git pull --rebase --autostash` prevent competing commits from blocking the write-back.

**Table 11. Workflow steps.**

| # | Step | Command / action |
|---|---|---|
| 1 | Checkout, Python 3.12, install | `actions/checkout@v4`, `setup-python@v5`, `pip install -r requirements.txt` |
| 2 | Lint and test | `ruff check .`, `pytest -q` |
| 3 | Register, EDA, prepare | `register_engine_data.py`, `engine_eda.py`, `prepare_engine_data.py` |
| 4 | Publish / download splits | artifact `motorwatch-engine-splits` |
| 5 | Tune, track, save | `tune_engine_models.py` (24 candidates logged to MLflow) |
| 6 | Commit back | `git add` → `git commit -m "... [skip ci]"` → `git push` |

The workflow makes the pipeline reproducible on a fresh clone: the model job never assumes files left behind by a local run. The committed artefacts are the model bundle and `models/engine_build_info.json`; generated reports and notebook exports are deliberately gitignored and rebuilt by their own scripts. The green run is shown in Appendix F, Figure 12, and the CI job separately verifies the split hand-off.

## 8. Output Evaluation and Results

### Methodology

`scripts/evaluate_engine_final.py` verified the recorded test hash, fitted isotonic calibration on validation only, chose the operating point on validation and scored the test split **once**. Calibration and threshold fitting never touched the test split.

**Table 12. Final test results (n = 2,931; 1,848 faulty).**

| Metric | Raw model | Calibrated |
|---|---|---|
| Threshold | 0.43 | 0.41 |
| Accuracy / precision / recall / F1 | 0.66 / 0.66 / 0.94 / 0.78 | 0.66 / 0.66 / 0.94 / 0.78 |
| ROC-AUC / PR-AUC | **0.70 / 0.80** | 0.70 / 0.79 |
| Brier / log-loss | **0.21 / 0.60** | 0.21 / 0.61 |
| Brier baseline (prevalence) | 0.23 | 0.23 |

The raw and calibrated models produce identical confusion matrices: 1,745 faulty readings caught and 901 healthy ones flagged, out of 1,848 and 1,083 respectively. Isotonic calibration fitted on 2,930 validation rows did not improve Brier (both 0.21 after rounding; full precision in `reports/engine_final_metrics.json`) and slightly worsened log-loss (0.61 versus 0.60), so it is reported and rejected. The probability output should therefore be read as a ranking score, not a calibrated failure probability.

**Table 13. Wilson 95% confidence intervals on the test split.**

| Metric | Estimate | 95% CI |
|---|---|---|
| Precision | 0.66 | 0.64 – 0.68 |
| Recall | 0.94 | 0.93 – 0.95 |
| Accuracy | 0.66 | 0.64 – 0.67 |

The intervals quantify the practical story: recall is reliably high (0.93–0.95), while precision stays near the 63% base rate (0.64–0.68). The model is consistent at finding faults but cannot certify health.

**Table 14. Operating points on the validation split (threshold fixed before test scoring).**

| Threshold | Precision | Recall | F1 | Readings flagged |
|---|---|---|---|---|
| 0.30 | 0.64 | 1.00 | 0.78 | 98.7% |
| 0.43 (selected) | 0.66 | 0.95 | 0.78 | 90.3% |
| 0.50 | 0.69 | 0.86 | 0.77 | 78.2% |
| 0.60 | 0.74 | 0.69 | 0.72 | 58.6% |
| 0.70 | 0.80 | 0.46 | 0.58 | 36.1% |

Raising the threshold to 0.70 improves precision to 0.80 but catches fewer than half the failures; lowering it to 0.30 catches all of them and flags nearly every reading. F1 is flat between 0.30 and 0.50, so the selected point is a recall-first choice about inspection cost, not a metric optimum.

![Figure 5 — Test confusion matrix](reports/figures/engine_12_test_confusion.png)

**Figure 5.** Test confusion matrix: TN 182, FP 901, FN 103, TP 1,745.

The matrix makes the cost concrete: 103 failures are missed and 901 healthy readings are sent for inspection. At the chosen point the false-alarm cost dominates in absolute volume, while the 103 misses dominate in consequence — the reason §9 keeps human review in the loop.

![Figure 6 — Validation versus test](reports/figures/engine_13_validation_test.png)

**Figure 6.** Validation and test metrics are close, so there is no split-specific result to explain.

Validation ROC-AUC 0.70 and test ROC-AUC 0.70 agree to two decimals, and the metric bars in Figure 6 move by at most 0.01. This is evidence that the validation-based design decisions carried over to the frozen split; no post-hoc explanation of a test dip is needed.

![Figure 7 — Permutation importance](reports/figures/engine_11_importance.png)

**Figure 7.** Permutation importance: RPM dominates, fuel pressure and the oil-pressure ratio follow, temperatures contribute little.

The model relies on the same features EDA identified, which makes its behaviour explainable to a maintenance team and consistent with Table 4. Evidence tiers: Tier 1 = real engine data (reported here); Tier 2 = earlier simulator, not submitted; Tier 3 = no run-to-failure data collected.

**Table 15. Evidence pack for submission.**

| Artefact | State |
|---|---|
| Repository link and folder screenshot | `michiganapp/motorwatch`; `docs/evidence/01_github_folder_structure.png` |
| Successful `pipeline.yml` run screenshot | ML Pipeline #5; `docs/evidence/02_workflow_success.png` |
| Community Cloud link and app screenshot | URL on cover; `docs/evidence/03_streamlit_prediction.png` |
| Final PDF and executed notebook HTML | Built; 13-page PDF, 17 executed code cells |

## 9. Actionable insights and recommendations

**Table 16. Prioritised recommendations.**

| Priority | Recommendation | Evidence | Expected effect |
|---|---|---|---|
| 1 | Use the model as a **high-recall triage queue**, with human review before action | Test recall 0.94, 1,745 of 1,848 faults caught | Shortens the inspection list without autonomous shutdown |
| 2 | Treat **low RPM as a scheduling trigger**, not a verdict | 88.3% fault rate in the slowest decile, 42.5% in the fastest | Concentrates checks where risk is about twice as high |
| 3 | **Do not build temperature-only alerts** | Class medians differ by at most 0.60 °C | Avoids an alert stream that is mostly false |
| 4 | Set the **threshold from inspection cost** per site | Table 14: precision 0.64 → 0.80 over thresholds 0.30 → 0.70 | Aligns the operating point with real costs, not F1 |
| 5 | **Keep a human in the loop** | ROC-AUC 0.70, Brier 0.21 vs 0.23 baseline | Prevents ranking scores being read as failure likelihoods |
| 6 | **Collect better evidence before more tuning** | Three families within 0.01 ROC-AUC; max inter-sensor r = 0.07 | Service history and time-ordered data raise the ceiling |

The first four are operational; the last two are strategic. The model's value lies in ordering a work queue — it reliably puts faulty readings near the top but cannot certify the healthy ones. Because the false-positive volume is high (901 in 2,931 readings), any deployment must confirm that a technician can work the queue before it is trusted; a threshold control in the app would let each site see that volume for itself. The strategic recommendation follows from the evidence that all three model families land within 0.01 ROC-AUC and the sensors are nearly independent: further tuning of the same six instantaneous readings is unlikely to help as much as new data.

## 10. Limitations and ethics

- **Weak signal.** ROC-AUC 0.70 is the observed ceiling across three families, and RPM contributes most of it.
- **Poor calibration.** Brier 0.21 barely beats the 0.23 prevalence baseline; isotonic calibration did not improve it. Outputs must not be read as failure probabilities.
- **High false-alarm volume.** At the selected threshold 901 of 1,083 healthy test readings are flagged; the model is a filter, not an autonomous controller.
- **No time dimension.** Without timestamps or engine identifiers there is no lead time, degradation trend or per-engine baseline, so RUL claims are impossible.
- **Single dataset and split.** One supplied file, one stratified split, no external validation;Wilson intervals describe sampling noise within that split only.
- **Label provenance.** The 0/1 mapping follows the problem statement; no separate data dictionary was supplied, so an inverted or partial definition could not be detected from the data alone.

No personal data is used. The app is a decision aid: it must not autonomously stop equipment or be used in a safety-critical context. False positives consume inspection time and false negatives risk breakdowns; the chosen threshold favours recall and should be reviewed with operations before production use.

## 11. Conclusion and future work

MotorWatch has a complete, reproducible pipeline on the official data: validated registration, EDA that identifies the usable signal and its limits, leakage-safe splits, tuned and tracked models, one frozen test evaluation, a Streamlit predictor and an end-to-end Actions workflow that commits artefacts back to main. The honest conclusion is a modest ranking signal — test ROC-AUC 0.70 and recall 0.94 at precision 0.66 — not a deployable high-precision alarm.

Future work, in priority order: (1) collect service history, engine identifiers and time-ordered sensor readings so degradation can be modelled; (2) validate the threshold against actual inspection and breakdown costs at a site; (3) add a threshold control and a calibration diagnostic to the predictor; (4) test the workflow on a second dataset before treating ROC-AUC 0.70 as a ceiling. These steps address the information limit directly; further tuning of the same six sensors has already been shown to add little.

<div class="page-break"></div>

## Appendix A — Reproduction commands

```bash
.venv/bin/python scripts/register_engine_data.py
.venv/bin/python scripts/engine_eda.py
.venv/bin/python scripts/prepare_engine_data.py
.venv/bin/python scripts/tune_engine_models.py
.venv/bin/python scripts/evaluate_engine_final.py   # run ONCE
.venv/bin/python scripts/build_final_figures.py
.venv/bin/python scripts/build_final_notebook.py   # final notebook + HTML
.venv/bin/python scripts/build_report_pdf.py --source docs/FINAL_REPORT_CONCISE.md --pdf docs/Rajeesh_Vengilatt_MotorWatch_FinalReport.pdf
.venv/bin/python scripts/build_report_docx.py --source docs/FINAL_REPORT_CONCISE.md --docx docs/Rajeesh_Vengilatt_MotorWatch_FinalReport.docx
.venv/bin/streamlit run app.py
.venv/bin/pytest -q && .venv/bin/ruff check .
```

## Appendix B — Raw code and representative outputs

```python
# pages/1_Predict.py — inputs → DataFrame → features → probability
reading = pd.DataFrame([{"Engine rpm": rpm, "Lub oil pressure": oil_pressure,
                         "Fuel pressure": fuel_pressure, "Coolant pressure": coolant_pressure,
                         "lub oil temp": oil_temp, "Coolant temp": coolant_temp}])
X = add_engine_features(reading)[FEATURES]
probability = float(model.predict_proba(X)[0, 1])
```

Excerpt of `reports/engine_final_metrics.json` (rounded here; full precision retained in the record):

```json
{
  "stage": "engine-final-test", "evaluation_count": 1,
  "test_split_sha256": "ebacbffe3932cde0...",
  "raw_model": {
    "threshold": 0.43, "accuracy": 0.66, "precision": 0.66, "recall": 0.94,
    "f1": 0.78, "roc_auc": 0.70, "pr_auc": 0.80, "brier": 0.21,
    "confusion_matrix": {"tn": 182, "fp": 901, "fn": 103, "tp": 1745}
  },
  "calibrated_model": {"brier": 0.21, "pr_auc": 0.79, "roc_auc": 0.70}
}
```

The complete candidate records, MLflow parameters and test record are in the repository; only a sample is printed here.

## Appendix C — Extended tables and additional plots

**Table 17. Cross-validation fold detail from the MLflow comparison record (ROC-AUC, rounded).**

| Model | Fold 1 | Fold 2 | Fold 3 | Mean CV | Validation |
|---|---|---|---|---|---|
| Random Forest | 0.70 | 0.69 | 0.70 | 0.69 | 0.69 |
| Gradient Boosting | 0.70 | 0.69 | 0.70 | 0.70 | 0.70 |
| HistGradientBoosting | 0.70 | 0.69 | 0.70 | 0.70 | 0.70 |

The fold spread is 0.01 or less for every family. The table supports §5's conclusion that model choice within these three families is not statistically decisive, and it is reproduced from the machine record rather than re-typed from memory.

![Figure 8 — Validation ROC curve](reports/figures/engine_07_roc_curve.png)

**Figure 8.** Validation ROC curve supporting §5 and §8: ROC-AUC 0.70 with a curve close to the diagonal.

![Figure 9 — Validation calibration curve](reports/figures/engine_10_calibration.png)

**Figure 9.** Validation calibration curve supporting §8: the raw scores track the base rate closely, which is why isotonic calibration was tested and then rejected.

![Figure 10 — Standardised condition profile](reports/figures/engine_05_condition_profile.png)

**Figure 10.** Standardised sensor profile by condition supporting §3.4: RPM is the only channel with a visible separation; temperature bands overlap.

## Appendix D — Data dictionary and model card

**Table 18. Data dictionary (`engine_data.csv`).**

| Field | Type | Range after cleaning | Meaning |
|---|---|---|---|
| Engine rpm | integer | 61–2,239 | Crankshaft speed |
| Lub oil pressure | float | 0–7.27 bar | Lubricating-oil pressure |
| Fuel pressure | float | 0–21.14 bar | Fuel supply pressure |
| Coolant pressure | float | 0–7.48 bar | Coolant pressure |
| lub oil temp | float | 71.32–89.58 °C | Oil temperature |
| Coolant temp | float | 61.67–118.37 °C | Coolant temperature |
| Engine Condition | binary | 0 / 1 | 0 healthy, 1 faulty |

**Table 19. Model card.**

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

## Appendix E — External research and references

These sources informed the method choices. No text, code or figure was copied from them; the dataset itself was supplied with the capstone brief.

| Source | What it supported here |
|---|---|
| Breiman, L. (2001), *Random Forests*, Machine Learning 45, 5–32 | Random Forest as a candidate family |
| Friedman, J. H. (2001), *Greedy function approximation: a gradient boosting machine*, Annals of Statistics 29(5), 1189–1232 | Gradient Boosting and its shallow-tree configuration |
| Hastie, Tibshirani & Friedman (2009), *The Elements of Statistical Learning*, 2nd ed., Springer | Cross-validation, grid search and model selection |
| Saito & Rehmsmeier (2015), *The precision-recall plot is more informative than the ROC plot when evaluating classifiers on imbalanced datasets*, PLOS ONE 10(3), e0118432 | PR-AUC and the 63% no-skill baseline in §8 |
| Zadrozny & Elkan (2002), *Transforming classifier scores into accurate multiclass probability estimates*, KDD | Isotonic calibration trial on validation only |
| Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, JMLR 12, 2825–2830 | Implementation of grids, metrics and permutation importance |
| Zaharia et al. (2018), *Accelerating the Machine Learning Lifecycle with MLflow*, IEEE Data Engineering Bulletin 41(4) | Tracking all 24 candidate configurations |
| Matzka (2020), *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine Learning Repository | Benchmark context from the earlier prototype; not part of submitted results |
| Streamlit documentation (`streamlit.io/docs`) and GitHub Actions documentation (`docs.github.com/actions`) | Deployment and workflow implementation in §§6–7 |

## Appendix F — Additional checks, error analysis and submission evidence

**Table 20. Checks performed beyond the main-body results.**

| Check | Result | Interpretation |
|---|---|---|
| Missing values / duplicates | 0 / 0 | No imputation or de-duplication decision can leak across splits |
| Range flag | 1 of 19,535 coolant readings at 195.53 °C (<0.01%) | Flagged at registration, removed in preparation |
| Largest sensor-to-sensor correlation | 0.07 | No redundancy or collinearity to correct |
| Engineered ratio correlations | \|r\| ≤ 0.02 | Ratios add no linear signal; confirmed by the tuned models |
| Leakage guard | Target excluded; non-finite check passed | No label leakage in the 10-column matrix |
| Test hash verification | SHA-256 `ebacbffe3932cde0…` matched the manifest | The frozen split was the one prepared earlier |
| Calibration check | Isotonic Brier 0.21 vs raw 0.21 on test | Calibration did not help; raw scores are reported |
| Test scoring count | 1 | No threshold or model was changed after looking at test results |

![Figure 11 — Repository folder structure](docs/evidence/01_github_folder_structure.png)

**Figure 11.** GitHub repository folder structure — evidence for rubric area 1 (data registration): `data/`, `scripts/`, `src/`, `models/`, `reports/`, `notebooks/` and `.github/workflows/` are present.

![Figure 12 — Successful workflow run](docs/evidence/02_workflow_success.png)

**Figure 12.** Green CI/ML Pipeline run for the retraining and commit-back workflow.

![Figure 13 — Streamlit prediction](docs/evidence/03_streamlit_prediction.png)

**Figure 13.** Streamlit Community Cloud app screenshot: a live prediction showing the class, probability and recommendation.
