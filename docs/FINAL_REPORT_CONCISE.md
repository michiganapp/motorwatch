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

MotorWatch takes the capstone's official `engine_data.csv` from a raw file to a deployed predictor. The submission covers registration, exploratory analysis, preparation, tuned and tracked models, a Streamlit app for reviewers, and a GitHub Actions workflow that commits refreshed artefacts back to main. Section 1 explains how the report is organised, what it sets out to answer, and the rules that were fixed before any results were produced.

The file holds 19,535 readings from six engine sensors, and 63.05% are labelled faulty. The signal is real but weak. Fault rate falls from 88.3% in the slowest RPM decile to 42.5% in the fastest, rising fuel pressure lifts risk from 51.5% to 69.7% across quintiles, and class temperatures never differ by more than 0.60 °C. No pair of sensors correlates above 0.07, so each channel mostly carries its own noise. I derived four physical ratio features and persisted a stratified 70/15/15 split with SHA-256 hashes. Three approved ensembles — Random Forest, Gradient Boosting and HistGradientBoosting — were tuned with 3-fold cross-validation. Gradient Boosting won at validation ROC-AUC 0.70, though its margin over the others was 0.01 or less.

The frozen test split was scored once, after its hash was checked. The model reached **ROC-AUC 0.70**, **PR-AUC 0.80**, **accuracy 0.66**, **precision 0.66**, **recall 0.94** and **F1 0.78**, catching 1,745 faulty readings and flagging 901 healthy ones. Isotonic calibration, fitted on validation only, left the test Brier score unchanged at 0.21 against a 0.23 prevalence baseline, so the raw model is the one reported. The app is live at the URL on the cover, and the Actions workflow is green.

The result is best read as a triage tool, not an alarm. Six instantaneous sensors cannot support high-precision fault detection. Low RPM and rising fuel pressure make useful inspection triggers, a technician should stay in the loop, and the next real gain will come from service history and time-ordered readings rather than another tuning round.

## 1. Business problem and objectives

### 1.1 Business context and decision

Unplanned engine failure costs money, downtime and, in the worst case, safety. The brief asks for a pipeline that analyses the engine data, tunes models, automates deployment through GitHub Actions and Streamlit, and supports proactive maintenance. The decision itself is asymmetric: a missed failure risks a breakdown, while a false alarm spends technician time and slowly erodes trust in the alerts. No cost figures were supplied, so I have not invented a cost function. Instead the report gives the full precision–recall trade-off (Table 14) and explains the operating point chosen.

### 1.2 Research questions and scope

Four questions guided the work:

- **RQ1 — Reproducibility.** Can a fresh clone register, validate and prepare the data and still produce the same splits (§§2–4)?
- **RQ2 — Auditability.** Can each modelling choice be traced back to an explicit grid, cross-validation score and MLflow record (§5)?
- **RQ3 — Serving.** Can the selected model be served through an input-driven app that reuses the training feature pipeline (§6)?
- **RQ4 — Automation.** Can one end-to-end workflow train, evaluate and commit artefacts back to main (§7)?

Lead time and remaining-useful-life claims are out of scope. The data has no timestamps and no engine identifier, so neither can be estimated honestly. Earlier AI4I and simulator work remains in the repository for provenance but is not submitted evidence.

### 1.3 Report structure

**Table 1. Structure of this report and where each rubric area is evidenced.**

| Section | Contents | Rubric area |
|---|---|---|
| §2 | Registration checks, split summary, governance | Data registration (2) |
| §3 | Univariate → bivariate → multivariate → decile → signal strength | EDA (3) |
| §4 | Cleaning, ratios, stratified splits, leakage guard | Data preparation (4) |
| §5 | Tuning, comparison, tracking | Model building (6) |
| §6 | Streamlit predictor and deployment evidence | Model deployment (12) |
| §7 | `pipeline.yml` steps, artefact hand-off, commit-back | Automated workflow (15) |
| §8 | Frozen test results, confidence intervals, calibration | Output evaluation (8) |
| §9 | Prioritised recommendations | Actionable insights (4) |
| §§10–11 | Limitations, ethics, conclusion and future work | Report quality (6) |
| A–F | Commands, code, extended tables, dictionary/model card, references, evidence | Report quality (6) |

Every table and figure is numbered and discussed in the text. Raw code sits only in Appendix B, and the executed notebook is submitted as a separate file.

### 1.4 Evaluation principles

Three rules were fixed before the test set was touched. Accuracy would not be the headline metric, because answering "faulty" every time already scores 63.05%. Every model and threshold decision would be made on validation. And the test split would be scored **once**, with its SHA-256 hash checked before and after. Metrics, figures and run IDs are written to JSON rather than typed into this PDF, so the report cannot drift away from the record.

## 2. Data Registration and Governance

### Methodology

The canonical file at `data/engine_data.csv` is checked by `scripts/register_engine_data.py`. The script confirms the seven columns, numeric sensor types, the binary target, plausible operating ranges and a believable faulty rate, then prints a schema and summary and writes `reports/engine_data_registration.json`. It tolerates range breaches in up to 0.1% of rows, which lets a genuine sensor fault be flagged rather than silently accepted. One coolant reading of 195.53 °C trips that check: a pressurised cooling system boils near 120–130 °C, so the value is a sensor or unit fault and is removed during preparation. Labels follow the problem statement (1 = faulty), and no personal data is involved.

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

These checks matter downstream for three reasons. The schema and dtype checks guarantee that the 10-column model matrix can be built without coercion. Zero missing values and zero duplicates mean no imputation or de-duplication decision can leak across splits. The class counts make the 63.05% baseline explicit, and that baseline decides which metrics are worth reporting. The split hash is the audit anchor: `scripts/evaluate_engine_final.py` refuses to score a test set whose hash differs from the manifest, so a changed split cannot quietly produce results that look comparable.

**Provenance.** The data lineage is identical to the one registered in the interim report: the same canonical `data/engine_data.csv` supplied with the brief, the same registration script and checks, the same stratified 70/15/15 split persisted with SHA-256 hashes and published as a CI artifact. The interim report deliberately froze the test split and recorded the principle that the test set is scored once, in the final report; that commitment is honoured in §8, behind the hash gate above. No step of the final pipeline re-samples, re-splits or re-weights the data, so the frozen test metrics are directly comparable with the validation numbers in §5.

**Governance.** Three controls carry the governance story beyond the registration checks themselves. The 0.1% tolerance rule lets a genuine sensor fault be flagged rather than silently accepted, while a systematic unit or parsing error would still fail the check. The split hashes make the one-look rule enforceable rather than a promise. And the splits travel between CI jobs as a published artifact, so every run of the pipeline consumes the same persisted data rather than re-deriving it. One risk is accepted and documented rather than mitigated: labels follow the problem statement (1 = faulty), but no data dictionary was supplied, so an inverted or partial label definition could not be detected from the data alone. The business narrative in §9 is consistent with the stated mapping — low RPM and rising fuel pressure mark faulty units — but that consistency is an assumption, not a verified fact.

**Evidence.** The repository folder structure required by the first rubric area appears in Appendix F, Figure 13.

## 3. Exploratory Data Analysis

### Methodology

The three views answer different questions. Univariate analysis shows how the label and each sensor are distributed. Bivariate analysis shows how far the classes separate on one sensor relative to its spread. Multivariate analysis asks whether sensor combinations carry signal that individual sensors miss. Figures are generated from the registered CSV at 200 dpi into `reports/figures/`; the flagged coolant row is excluded, leaving 19,534 readings.

### 3.1 Data collection and background

The brief supplied `engine_data.csv` for small and large engines — vehicles, generators and compact machinery. It contains six sensor readings and a binary condition label, with no timestamps or engine identifiers. Collection and registration details are in notebook §1 and `reports/engine_data_registration.json`. The missing identifier settles one design question immediately: readings cannot be grouped by engine, so per-engine baselines and lead-time analysis are impossible.

### 3.2 Data overview

The registered file has 19,535 rows, 7 columns and 63.05% faulty readings (Table 2). Removing the single range flag leaves 19,534 readings for EDA. Pressure minima are below 0.01 bar rather than exact zeros, so there is no missing-sensor sentinel hiding in the data. RPM is right-skewed (0.93) with a median of 746 and an interquartile range of 341 rpm; fuel pressure has the longest tail (median 6.20 bar, maximum 21.14).

### 3.3 Univariate analysis

![](reports/figures/engine_01_class_balance.png)

**Figure 1.** Class balance: 12,317 faulty (63.05%) versus 7,218 healthy (36.95%).

The majority-class problem is visible before any model is trained. A constant "faulty" answer scores 63.05% accuracy, so accuracy by itself says nothing about value. The no-skill line for precision–recall is therefore 0.63, not 0.50.

![](reports/figures/engine_02_sensor_distributions.png)

**Figure 2.** Sensor distributions by condition: healthy (green) and faulty (red) histograms overlap heavily everywhere. The RPM panel shows the clearest displacement, with the faulty mass shifted to lower rpm; the lub oil temp panel is bimodal and the faulty mass concentrates in the low-temperature mode; fuel pressure carries the longest right tail (maximum 21.14 bar).

The histograms confirm what Table 3 quantifies. Temperature and coolant pressure share one distribution across the two classes, while RPM and fuel pressure separate weakly, with the faulty mass shifted to lower RPM and higher pressure. The right-skewed tails are the reason tree-based models were preferred over linear ones: a linear model must fight the skew, whereas axis-parallel splits are invariant to any monotone transform of the inputs. No rescaling or transformation was applied — the six sensors enter the models in raw units plus four ratios, and the tuning grids in §5 confirm that shallow trees extract what signal exists.

### 3.4 Bivariate analysis

![](reports/figures/engine_03_sensor_by_condition.png)

**Figure 3.** Sensor readings by condition: a visible RPM shift, weak pressure shifts, and near-identical temperatures.

**Table 3. Sensor means and medians by class.**

| Sensor | Healthy mean | Faulty mean | Difference | Healthy median | Faulty median |
|---|---|---|---|---|---|
| Engine rpm | 885.00 | 736.32 | −148.68 | 843 | 690 |
| Lub oil pressure (bar) | 3.22 | 3.35 | +0.13 | 3.07 | 3.21 |
| Fuel pressure (bar) | 6.24 | 6.90 | +0.66 | 5.82 | 6.42 |
| Coolant pressure (bar) | 2.37 | 2.32 | −0.05 | 2.18 | 2.16 |
| Lub oil temp (°C) | 78.02 | 77.42 | −0.60 | 77.09 | 76.66 |
| Coolant temp (°C) | 78.80 | 78.20 | −0.60 | 78.77 | 78.10 |

RPM is the only sensor that moves by about half a standard deviation (148.68 rpm against an overall SD of 267.61). Fuel pressure shifts by 0.66 bar, roughly a quarter SD. Temperature differences top out at 0.60 °C, well inside the natural spread (oil-temperature SD 3.11 °C). The box plots overlap heavily for every sensor, and no single threshold isolates faults. The model has to pool weak evidence.

### 3.5 Multivariate analysis

![](reports/figures/engine_04_correlation_heatmap.png)

**Figure 4.** Correlation structure: sensors are almost independent of each other and of the label.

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

Only RPM clears |0.12|, and even that explains about 7% of label variance. More useful for feature selection is how little the sensors correlate with each other: the largest pairwise coefficient is 0.07, between oil and coolant temperature. There is no redundancy to drop and no collinearity for a model to exploit, which also explains why the four engineered ratios add no linear signal. Section 5 confirms they do not change the ranking result.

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

The gradient roughly halves fault risk between the slowest and fastest deciles. One small reversal at deciles 8–9 is consistent with sampling noise at about 1,950 readings per bin. Fuel pressure gives a weaker gradient, 51.5% to 69.7% across quintiles. Even the safest RPM band is faulty 42.5% of the time, so RPM ranks risk but never rules it out.

1. **Low RPM is the clearest marker.** Fault rate runs from 88.3% to 42.5% across deciles, but it is not a verdict.
2. **Rising fuel pressure is a second, weaker signal.** It is usable only in combination with other evidence.
3. **Temperature is not diagnostic.** Class medians differ by at most 0.60 °C.
4. **The sensors are nearly independent.** The largest inter-sensor correlation is 0.07, which caps ROC-AUC near 0.70.
5. **There is no time dimension.** Without timestamps, no lead time, degradation trend or per-engine baseline can be estimated.

### 3.7 Signal strength: how much separation the data can support

The tables above quantify separation in raw units. Two derived measures put all six sensors on one comparable scale: the ROC-AUC of each sensor read alone against the label, and the faulty-versus-healthy mean difference in units of the sensor's overall standard deviation. Both were computed on the 19,534 registered readings used for EDA.

The two orderings agree exactly. Engine rpm leads on both measures (AUC 0.669; 0.56 SD), followed by fuel pressure (0.580; 0.24 SD) and lub oil temp (0.569; 0.19 SD); the remaining three sensors sit between 0.508 and 0.538, barely above chance. A single-sensor reading of rpm alone therefore captures most of the separation the final model achieves on the frozen test split (ROC-AUC 0.699, §8): the other five sensors and the four engineered ratios together add roughly 0.03.

This is the multivariate story in one sentence. Because the sensors are nearly independent of each other (largest pairwise correlation 0.07) and nearly independent of the label, there is no composite signature to exploit, and the achievable ceiling is set by the data rather than by the model family. It also explains why the engineered ratios carry no linear signal — a ratio of two nearly independent variables is still nearly independent of the label — and why the tuned models in §5 confirm no material gain from them. The practical consequence for the business is in §9: the predictor should rank risk, not adjudicate it.

## 4. Data Preparation

### Methodology

`scripts/prepare_engine_data.py` loads the CSV directly from the repository's `data/` folder. It removes the single implausible coolant reading, checks for duplicates (none), derives four ratio features, and writes a stratified 70/15/15 split with a SHA-256 hash per split into `data/processed/engine/` plus `split_manifest.json`. A leakage guard rejects a non-finite design matrix or a target that has slipped into the feature list. CI passes the split directory between jobs as the `motorwatch-engine-splits` artifact.

**Table 6. Persisted splits.**

| Split | Rows | Share | Faulty | Faulty rate |
|---|---|---|---|---|
| Train | 13,673 | 70% | 8,621 | 63.05% |
| Validation | 2,930 | 15% | 1,847 | 63.04% |
| Test | 2,931 | 15% | 1,848 | 63.05% |

Stratification keeps prevalence stable across the three partitions, so validation and test scores are comparable and not distorted by class shift. Validation absorbs every model and threshold choice; the test split is opened once, in §8. The recorded hash is checked again at evaluation time, which turns the one-look rule into something enforceable rather than a promise.

**Table 7. Engineered features and measured value.**

| Feature | Formula | Physical meaning | r with condition |
|---|---|---|---|
| temp_diff | Coolant − oil temperature | Thermal gap between coolant and oil | −0.00 |
| fuel_coolant_ratio | Fuel / coolant pressure | Fuel-to-coolant pressure balance | −0.01 |
| oil_fuel_ratio | Oil / fuel pressure | Lubrication-to-fuel pressure balance | −0.02 |
| rpm_per_oil_pressure | RPM / oil pressure | Speed per unit of oil pressure | −0.02 |

The ratios were specified from mechanical reasoning before any modelling. Their negligible correlation stays in the report because it is a real finding: a physically plausible feature does not automatically add information, and the tuned models confirm there is no material gain. All seven original columns carry sensor or target information, so none was dropped as irrelevant.

## 5. Model Building with Experimentation Tracking

### Methodology

Three approved ensembles were tuned over explicit grids of eight candidates each, 24 in total, with stratified 3-fold cross-validation on the training split and ROC-AUC as the selection score. The best configuration in each family was refitted and scored once on validation, and the overall winner was saved with joblib. Before tuning, the model job downloads the splits from the `motorwatch-engine-splits` artifact. Every candidate parameter set, its CV scores and all three grid definitions were logged to MLflow under `motorwatch-detection`; the current run ID is recorded in `reports/engine_metrics.json`. The test split travels in the same artifact but is not evaluated here; it stays frozen until §8.

**Table 8. Tuning results (3-fold CV on train; validation scored once).**

| Model | Candidates | CV ROC-AUC | Validation ROC-AUC | Validation F1 |
|---|---|---|---|---|
| **Gradient Boosting** | 8 | **0.70** | **0.70** | **0.77** |
| HistGradientBoosting | 8 | 0.70 | 0.70 | 0.68 |
| Random Forest | 8 | 0.69 | 0.69 | 0.71 |

![](reports/figures/engine_06_model_comparison.png)

**Figure 5.** The three families are within 0.01 ROC-AUC on both cross-validation and validation.

A 0.01 spread is inside the noise of a 2,930-row validation set, so the choice between families is weak evidence. Gradient Boosting and HistGradientBoosting tie on ROC-AUC but differ by 0.09 on F1, which shows how much F1 depends on the threshold: ROC-AUC measures ordering, whereas F1 depends on where the cut is made. Cross-validation and validation agree to two decimals, the strongest sign that the small grids did not overfit.

**Table 9. Selected configuration.**

| Item | Value |
|---|---|
| Hyperparameters | learning_rate 0.03, max_depth 2, n_estimators 300 |
| Features / validation threshold | 6 sensors + 4 ratios / 0.43 |
| Saved artefact / tracking record | `models/engine_best.joblib` / `reports/engine_metrics.json` |

Depth 2 with a low learning rate tells us the model gains most of its lift from simple, additive effects. That matches the EDA, where RPM dominates and interactions are weak. The MLflow experiment record is shown in Appendix F, Figure 16: 38 logged runs, including every tuning candidate, with their status and timestamps.

## 6. Model Deployment

### Methodology

The Streamlit predictor in `pages/1_Predict.py` loads the committed model through a repository-relative path, collects the six sensor values into a single-row `pandas.DataFrame`, applies the same `add_engine_features` transformation used in training, and shows the predicted class, probability and a plain-language recommendation. The request path is six numeric inputs → one-row DataFrame → engineered ratios → model probability → threshold comparison → class and recommendation. `requirements.txt` pins every dependency, and `app.py` links to the predictor while keeping the operations console as secondary evidence.

The rubric requires Streamlit Community Cloud, and that is where the app runs. GitHub Codespaces is only a development and viva environment: its forwarded URL is temporary and access-controlled, so it cannot satisfy the link-plus-screenshot criterion. Hugging Face is not used. The deployed URL is on the cover, and the live check in Appendix F, Figure 15 (`docs/evidence/03_streamlit_prediction.png`) shows a sample reading classified **Faulty** at p = 0.64 against the 0.43 threshold, consistent with the model's validation behaviour.

**Table 10. Deployment checklist.**

| Requirement | State |
|---|---|
| Model loaded from repository path | Implemented (`models/engine_best.joblib`) |
| Inputs collected into a DataFrame | Implemented; six numeric inputs |
| Same feature pipeline as training | Implemented (`add_engine_features`) |
| Probability and recommendation shown | Implemented |
| `requirements.txt` committed | Yes, pinned versions |
| Live threshold slider | Implemented (default 0.4262, loaded from `engine_metrics.json`) |
| Community Cloud URL and screenshot | Deployed; URL on cover, screenshot in `docs/evidence/` |

The app is a reviewer-facing demonstration, not a control surface. It takes instantaneous readings and returns a triage recommendation; it has no service history, timestamps or engine identifiers, so it cannot estimate lead time. The predictor page carries a live threshold slider (default 0.4262, loaded from `engine_metrics.json` at startup), so reviewers can move the operating point themselves and watch the cost trade-off in Table 14 rather than accepting a single fixed decision.

## 7. Automated GitHub Actions Workflow

### Methodology

`.github/workflows/pipeline.yml` sets `permissions: contents: write` and runs the pipeline as two jobs. The `data` job installs, lints, tests, registers the dataset, runs EDA and prepares the stratified splits. The `model` job downloads those splits as the `motorwatch-engine-splits` artifact, tunes, tracks and evaluates the model, uploads the model and metrics, then commits the refreshed model bundle and build metadata back to `main` with `[skip ci]` so the workflow cannot trigger itself. It runs on every push to `main` and on `workflow_dispatch`. A `concurrency` group and `git pull --rebase --autostash` stop competing commits from blocking the write-back.

**Table 11. Workflow steps.**

| # | Step | Command / action |
|---|---|---|
| 1 | `data`: checkout, Python 3.12, install | `actions/checkout@v4`, `setup-python@v5`, `pip install -r requirements.txt` |
| 2 | `data`: lint and test | `ruff check .`, `pytest -q` |
| 3 | `data`: register, EDA, prepare | `register_engine_data.py`, `engine_eda.py`, `prepare_engine_data.py` |
| 4 | `data`: publish splits / `model`: download | artifact `motorwatch-engine-splits` |
| 5 | `model`: define, tune, track, evaluate | `tune_engine_models.py` (24 candidates logged to MLflow) |
| 6 | `model`: upload model and metrics | artifact `motorwatch-engine-model` |
| 7 | `model`: commit back | `git add models/...` → `git commit -m "... [skip ci]"` → `git push` |

The workflow makes the pipeline reproducible from a fresh clone: the model job never relies on files left behind by a local run. Only the model bundle and `models/engine_build_info.json` are committed; metrics are uploaded as an artifact, and generated reports and notebook exports are gitignored and rebuilt by their own scripts. The green run is in Appendix F, Figure 14; the artifact table in Figure 17 names both uploads with their sizes and SHA-256 digests, and the separate CI job checks the split hand-off.

## 8. Output Evaluation and Results

### Methodology

`scripts/evaluate_engine_final.py` checked the recorded test hash, fitted isotonic calibration on validation only, chose the operating point on validation, and scored the test split **once**. Neither calibration nor threshold fitting ever touched the test data.

**Table 12. Final test results (n = 2,931; 1,848 faulty).**

| Metric | Raw model | Calibrated |
|---|---|---|
| Threshold | 0.43 | 0.41 |
| Accuracy / precision / recall / F1 | 0.66 / 0.66 / 0.94 / 0.78 | 0.66 / 0.66 / 0.94 / 0.78 |
| ROC-AUC / PR-AUC | **0.70 / 0.80** | 0.70 / 0.79 |
| Brier / log-loss | **0.21 / 0.60** | 0.21 / 0.61 |
| Brier baseline (prevalence) | 0.23 | 0.23 |

Raw and calibrated models give identical confusion matrices: 1,745 faulty readings caught and 901 healthy ones flagged, out of 1,848 and 1,083. Isotonic calibration on 2,930 validation rows did not improve Brier (both round to 0.21; full precision is in `reports/engine_final_metrics.json`) and slightly worsened log-loss (0.61 versus 0.60), so it is reported and rejected. The probability should be read as a ranking score, not a calibrated chance of failure.

**Table 13. Wilson 95% confidence intervals on the test split.**

| Metric | Estimate | 95% CI |
|---|---|---|
| Precision | 0.66 | 0.64 – 0.68 |
| Recall | 0.94 | 0.93 – 0.95 |
| Accuracy | 0.66 | 0.64 – 0.67 |

The intervals tell the practical story. Recall is reliably high (0.93–0.95), while precision stays near the 63% base rate (0.64–0.68). The model is consistent at finding faults but cannot certify health.

**Table 14. Operating points on the validation split (threshold fixed before test scoring).**

| Threshold | Precision | Recall | F1 | Readings flagged |
|---|---|---|---|---|
| 0.30 | 0.64 | 1.00 | 0.78 | 98.7% |
| 0.43 (selected) | 0.66 | 0.95 | 0.78 | 90.3% |
| 0.50 | 0.69 | 0.86 | 0.77 | 78.2% |
| 0.60 | 0.74 | 0.69 | 0.72 | 58.6% |
| 0.70 | 0.80 | 0.46 | 0.58 | 36.1% |

Raising the threshold to 0.70 lifts precision to 0.80 but catches fewer than half the failures. Lowering it to 0.30 catches all of them and flags nearly every reading. F1 is flat between 0.30 and 0.50, so the selected point is a recall-first choice about inspection cost, not a metric optimum.

![](reports/figures/engine_12_test_confusion.png)

**Figure 6.** Test confusion matrix: TN 182, FP 901, FN 103, TP 1,745.

The matrix makes the cost concrete: 103 failures are missed and 901 healthy readings are sent for inspection. At this point the false alarms dominate in volume, while the 103 misses dominate in consequence. That is why §9 keeps human review in the loop.

![](reports/figures/engine_13_validation_test.png)

**Figure 7.** Validation and test metrics are close, so there is no split-specific result to explain.

Validation and test ROC-AUC both round to 0.70, and the metric bars in Figure 7 move by at most 0.01. The validation-based decisions therefore carried over to the frozen split, and no post-hoc explanation of a test dip is needed.

![](reports/figures/engine_11_importance.png)

**Figure 8.** Permutation importance: RPM dominates, fuel pressure and the oil-pressure ratio follow, temperatures contribute little.

The model leans on the same features EDA identified, which makes its behaviour explainable to a maintenance team and consistent with Table 4. Evidence tiers: Tier 1 is real engine data (reported here); Tier 2 is the earlier simulator, not submitted; Tier 3 is run-to-failure data, which was not collected.

**Table 15. Evidence pack for submission.**

| Artefact | State |
|---|---|
| Repository link and folder screenshot | `michiganapp/motorwatch`; `docs/evidence/01_github_folder_structure.png` |
| Successful `pipeline.yml` run screenshot | Green ML Pipeline run; `docs/evidence/02_workflow_success.png` |
| Community Cloud link and app screenshot | URL on cover; `docs/evidence/03_streamlit_prediction.png` |
| Final PDF and executed notebook HTML | Built; PDF plus HTML, 25 executed code cells, no empty outputs |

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

The first four recommendations are operational; the last two are strategic. The model's value is in ordering a work queue: it reliably puts faulty readings near the top but cannot certify the healthy ones. With 901 false positives in 2,931 readings, any deployment should confirm a technician can actually work the queue before trusting it, and the app's live threshold slider lets each site see that volume for itself at whatever precision it can afford. The strategic point follows from the evidence: all three families land within 0.01 ROC-AUC and the sensors are nearly independent, so more tuning of the same six instantaneous readings is unlikely to help as much as new data.

## 10. Limitations and ethics

- **Weak signal.** ROC-AUC 0.70 is the ceiling observed across three families, and RPM supplies most of it.
- **Poor calibration.** Brier 0.21 barely beats the 0.23 prevalence baseline, and isotonic calibration did not improve it. Outputs must not be read as failure probabilities.
- **High false-alarm volume.** At the selected threshold, 901 of 1,083 healthy test readings are flagged. The model is a filter, not an autonomous controller.
- **No time dimension.** With no timestamps or engine identifiers there is no lead time, degradation trend or per-engine baseline, so RUL claims are impossible.
- **One dataset, one split.** The study uses a single supplied file and a single stratified split, with no external validation; the Wilson intervals describe sampling noise within that split only.
- **Label provenance.** The 0/1 mapping follows the problem statement. No separate data dictionary was supplied, so an inverted or partial definition could not be detected from the data alone.

No personal data is used. The app is a decision aid and must not stop equipment on its own or be used in a safety-critical context. False positives cost inspection time; false negatives risk breakdowns. The chosen threshold favours recall and should be reviewed with operations before production use.

## 11. Conclusion and future work

MotorWatch now has a complete, reproducible pipeline on the official data: validated registration, EDA that identifies both the usable signal and its limits, leakage-safe splits, tuned and tracked models, one frozen test evaluation, a Streamlit predictor, and an end-to-end Actions workflow that commits artefacts back to main. The honest conclusion is a modest ranking signal — test ROC-AUC 0.70 and recall 0.94 at precision 0.66 — not a deployable high-precision alarm.

Future work, in priority order: (1) collect service history, engine identifiers and time-ordered sensor readings so degradation can be modelled; (2) validate the threshold against real inspection and breakdown costs at a site — the predictor's threshold slider already exposes the trade-off live, so this is a costing exercise, not a feature request; (3) add a calibration diagnostic to the predictor so the score's meaning is visible at the point of use; (4) test the workflow on a second dataset before treating ROC-AUC 0.70 as a ceiling. These steps attack the information limit directly. More tuning of the same six sensors has already been shown to add little.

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
.venv/bin/python scripts/build_final_report.py     # final DOCX + PDF (interim layout)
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

The complete candidate records, MLflow parameters and test record are in the repository, and the evaluation code itself is printed in notebook §7.1; only a sample is printed here.

## Appendix C — Extended tables and additional plots

**Table 17. Cross-validation fold detail from the MLflow comparison record (ROC-AUC, rounded).**

| Model | Fold 1 | Fold 2 | Fold 3 | Mean CV | Validation |
|---|---|---|---|---|---|
| Random Forest | 0.70 | 0.69 | 0.70 | 0.69 | 0.69 |
| Gradient Boosting | 0.70 | 0.69 | 0.70 | 0.70 | 0.70 |
| HistGradientBoosting | 0.70 | 0.69 | 0.70 | 0.70 | 0.70 |

The fold spread is 0.01 or less for every family. The table supports §5's conclusion that model choice within these three families is not statistically decisive, and it is reproduced from the machine record rather than re-typed from memory.

**Table 18. Complete 24-candidate tuning log, as recorded in MLflow run `d566fe87…` (3-fold CV ROC-AUC on the training split, four decimals as logged).**

| Family | Candidate | Hyperparameters | CV ROC-AUC |
|---|---|---|---|
| Random Forest | c0 | depth —, leaf 1, 200 trees | 0.6834 |
| Random Forest | c1 | depth —, leaf 1, 400 trees | 0.6845 |
| Random Forest | c2 | depth —, leaf 2, 200 trees | 0.6878 |
| Random Forest | c3 | depth —, leaf 2, 400 trees | 0.6891 |
| Random Forest | c4 | depth 12, leaf 1, 200 trees | 0.6938 |
| Random Forest | c5 | depth 12, leaf 1, 400 trees | **0.6948** |
| Random Forest | c6 | depth 12, leaf 2, 200 trees | 0.6941 |
| Random Forest | c7 | depth 12, leaf 2, 400 trees | 0.6947 |
| Gradient Boosting | c0 | lr 0.03, depth 2, 150 trees | 0.7004 |
| Gradient Boosting | c1 | lr 0.03, depth 2, 300 trees | **0.7021** |
| Gradient Boosting | c2 | lr 0.03, depth 3, 150 trees | 0.7013 |
| Gradient Boosting | c3 | lr 0.03, depth 3, 300 trees | 0.7005 |
| Gradient Boosting | c4 | lr 0.08, depth 2, 150 trees | 0.7016 |
| Gradient Boosting | c5 | lr 0.08, depth 2, 300 trees | 0.7006 |
| Gradient Boosting | c6 | lr 0.08, depth 3, 150 trees | 0.7000 |
| Gradient Boosting | c7 | lr 0.08, depth 3, 300 trees | 0.6958 |
| HistGradientBoosting | c0 | lr 0.03, 200 iters, 15 leaves | **0.7001** |
| HistGradientBoosting | c1 | lr 0.03, 200 iters, 31 leaves | 0.6955 |
| HistGradientBoosting | c2 | lr 0.03, 400 iters, 15 leaves | 0.6960 |
| HistGradientBoosting | c3 | lr 0.03, 400 iters, 31 leaves | 0.6895 |
| HistGradientBoosting | c4 | lr 0.08, 200 iters, 15 leaves | 0.6921 |
| HistGradientBoosting | c5 | lr 0.08, 200 iters, 31 leaves | 0.6822 |
| HistGradientBoosting | c6 | lr 0.08, 400 iters, 15 leaves | 0.6824 |
| HistGradientBoosting | c7 | lr 0.08, 400 iters, 31 leaves | 0.6722 |

The log is worth reading as a whole. Random Forest improves on every axis that limits capacity: capping depth at 12 lifts all four depth-12 rows above every unlimited row (0.6938–0.6948 against 0.6834–0.6891), so the unconstrained forest was overfitting the training folds. Gradient Boosting is the flattest family — its eight candidates span only 0.0064 ROC-AUC — and its best point (c1: learning rate 0.03, depth 2, 300 trees) is the lowest-capacity corner of the grid, matching Table 8. HistGradientBoosting shows the same preference in reverse order: its best candidate is the smallest capacity setting (0.7001) and its worst is the largest (0.6722), a 0.0279 spread that runs exactly opposite to what a strong-signal dataset would produce. Read together, the three families say the same thing the EDA says: the usable signal is weak, additive and mostly in RPM, and capacity beyond shallow trees buys nothing.

![](reports/figures/engine_07_roc_curve.png)

**Figure 9.** Validation ROC curve supporting §5 and §8: ROC-AUC 0.70 with a curve close to the diagonal.

![](reports/figures/engine_08_pr_curve.png)

**Figure 10.** Validation precision–recall curve: AP 0.80 against the 0.63 prevalence no-skill line. Precision stays above 0.85 until recall reaches about 0.25 and never falls to the prevalence line until the last few percent of recall, which is the shape §8 relies on when it reports PR-AUC 0.80 as the headline ranking score.

![](reports/figures/engine_10_calibration.png)

**Figure 11.** Validation calibration curve supporting §8: the raw scores track the base rate closely, which is why isotonic calibration was tested and then rejected.

![](reports/figures/engine_05_condition_profile.png)

**Figure 12.** Standardised sensor profile by condition supporting §3.4: RPM is the only channel with a visible separation; temperature bands overlap.

## Appendix D — Data dictionary and model card

**Table 19. Data dictionary (`engine_data.csv`).**

| Field | Type | Range after cleaning | Meaning |
|---|---|---|---|
| Engine rpm | integer | 61–2,239 | Crankshaft speed |
| Lub oil pressure | float | 0–7.27 bar | Lubricating-oil pressure |
| Fuel pressure | float | 0–21.14 bar | Fuel supply pressure |
| Coolant pressure | float | 0–7.48 bar | Coolant pressure |
| lub oil temp | float | 71.32–89.58 °C | Oil temperature |
| Coolant temp | float | 61.67–118.37 °C | Coolant temperature |
| Engine Condition | binary | 0 / 1 | 0 healthy, 1 faulty |

**Table 20. Model card.**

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

These sources informed the method choices. No text, code or figure was copied from them, and the dataset itself came with the capstone brief.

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

**Table 21. Checks performed beyond the main-body results.**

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

![](docs/evidence/01_github_folder_structure.png)

**Figure 13.** GitHub repository tree — evidence for rubric area 1 (data registration): the workflow, `data/`, `docs/`, `models/`, `pages/`, `scripts/` and `src/` folders are all present on `main`.

![](docs/evidence/02_workflow_success.png)

**Figure 14.** Green CI/ML Pipeline run for the retraining and commit-back workflow.

![](docs/evidence/03_streamlit_prediction.png)

**Figure 15.** Streamlit Community Cloud app screenshot: a live prediction showing the class, probability and recommendation.

![](docs/evidence/04_mlflow_run.png)

**Figure 16.** MLflow experiment `motorwatch-detection`: 38 logged runs, covering every tuning candidate plus the interim notebook and later pipeline runs, each with its status and creation time.

![](docs/evidence/05_actions_artifacts.png)

**Figure 17.** Artifacts uploaded by the pipeline: the split bundle (`motorwatch-engine-splits`, 581 KB) and the model plus metrics (`motorwatch-engine-model`, 55.1 KB), each with a SHA-256 digest.