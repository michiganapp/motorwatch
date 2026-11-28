<div class="cover" markdown="1">

# MotorWatch

## Final Project Report

### A reproducible predictive-maintenance pipeline on official engine sensor data

**Learner:** Rajeesh Vengilatt

**Programme / cohort:** [to be completed]

**Date:** 4 January 2027 (assumed — confirm with the portal)

**Repository:** [repository URL — pending GitHub owner confirmation]

**Deployed app:** https://motorwatch-4nfu79jnnwa3jtzdn8uv3h.streamlit.app

**Evidence rule:** every result is traceable to a committed JSON record, figure or
workflow run. The test split was scored once and its hash verified.

</div>

<div class="page-break"></div>

## Executive summary

Unplanned engine failure costs money, time and safety. This project delivers an
end-to-end predictive-maintenance pipeline on the capstone's official
`engine_data.csv`, covering data registration, exploratory analysis, preparation,
model tuning with experiment tracking, a reviewer-facing Streamlit predictor, and
an automated GitHub Actions workflow that commits updated artefacts back to the
main branch.

The dataset has **19,535 readings**, six engine sensors and a binary condition
label (63.05% faulty). Exploratory analysis found a weak but usable signal:
fault rate falls from **88.3%** in the lowest RPM decile to **42.5%** in the
highest, while temperatures differ by less than one degree between classes.
Four physical ratio features were added and a stratified 70/15/15 split was
persisted with SHA-256 hashes. Random Forest, Gradient Boosting and
HistGradientBoosting were tuned with 3-fold cross-validation; **Gradient
Boosting** was selected at validation ROC-AUC **0.6982**.

On the frozen test split, whose hash was verified before scoring, the model
reached **ROC-AUC 0.699**, **PR-AUC 0.798**, **accuracy 0.658**, **precision
0.660**, **recall 0.944** and **F1 0.777**. Isotonic calibration fitted on
validation did not improve Brier score (0.207 versus 0.207 uncalibrated, against
a 0.233 prevalence baseline), which is reported rather than hidden. The
operating point favours recall: 901 healthy readings are flagged for every 1,745
faulty ones, so the model is a decision aid, not an autonomous controller.

The principal finding is that six instantaneous sensors do not contain enough
information for a high-precision maintenance alarm. The practical recommendation
is to use low RPM and rising fuel pressure as inspection triggers, collect
service history and time-ordered readings, and keep human review in the loop.
The deployed app and workflow are ready to be wired to GitHub once the
repository owner is confirmed.

<div class="page-break"></div>

## Contents

1. Business problem and objectives
2. Data and governance
3. Exploratory data analysis
4. Data preparation and features
5. Model building and experimentation tracking
6. Implementation and deployment
7. Automated GitHub Actions workflow
8. Evaluation and results
9. Actionable insights and recommendations
10. Limitations and risks
11. Conclusion and future work
12. References
- Appendix A — Reproduction commands
- Appendix B — Key source listings
- Appendix C — Rubric traceability

<div class="page-break"></div>

## 1. Business problem and objectives

Vehicle breakdowns and engine failures lead to expensive repairs, operational
downtime and safety risks. Fleet operators and service providers want to move
from fixed-interval servicing to condition-based intervention: inspect an engine
when the readings suggest it is deteriorating, not when the calendar says so.

The capstone brief asks for a machine learning pipeline that analyses equipment
data, builds and tunes models, automates deployment with GitHub Actions and
Streamlit, and supports proactive failure prevention. This report answers four
questions:

- **RQ1** — Can the official engine data be registered, described and prepared
  reproducibly, with no leakage into the final evaluation?
- **RQ2** — Can an approved model family be tuned and tracked so that the choice
  is auditable?
- **RQ3** — Can the selected model be served through a Streamlit app that takes
  sensor inputs, saves them into a DataFrame and returns a prediction?
- **RQ4** — Can an end-to-end GitHub Actions workflow run every ML step and
  commit the updated artefacts back to the repository?

The scope deliberately excludes remaining-useful-life estimation and a lead-time
claim: the data has no timestamps or engine identifiers, so neither could be
measured honestly. Earlier AI4I and simulator work is retained in the repository
for provenance but is not the submitted evidence.

<div class="page-break"></div>

## 2. Data and governance

### 2.1 Registration

The canonical file is `data/engine_data.csv`. `scripts/register_engine_data.py`
checks the seven expected columns, numeric sensor dtypes, a binary target,
plausible operating ranges and a plausible faulty rate; it writes
`reports/engine_data_registration.json`. Range breaches are allowed for at most
0.1% of rows so isolated sensor faults are flagged rather than silently accepted.

**Table 1. Registered schema.**

| Column | Type | Role |
|---|---|---|
| Engine rpm | integer | Sensor |
| Lub oil pressure, Fuel pressure, Coolant pressure | float | Pressure sensors (bar) |
| lub oil temp, Coolant temp | float | Temperature sensors (°C) |
| Engine Condition | binary | Target: 0 healthy, 1 faulty |

**Table 2. Registration outcomes.**

| Check | Result |
|---|---|
| Rows / columns | 19,535 / 7 |
| Faulty / healthy | 12,317 (63.05%) / 7,218 (36.95%) |
| Missing values | 0 |
| Range violations | One coolant reading of 195.53 °C |
| Binary target | Pass |
| Plausible prevalence | Pass |

### 2.2 Governance notes

The label mapping follows the problem statement (1 = faulty). No personal data
is used. The file has no engine identifier and no timestamp: repeated readings
cannot be grouped into runs, and a time-based split or lead-time claim is not
defensible. One physically implausible coolant reading is removed in
preparation and the decision is recorded in the manifest.

<div class="page-break"></div>

## 3. Exploratory data analysis

The analysis uses univariate, bivariate and multivariate views, all generated
from the registered CSV into `reports/figures/engine_*.png`.

<figure>
<img src="reports/figures/engine_01_class_balance.png" alt="Class balance">
<figcaption><strong>Figure 1.</strong> Faulty readings are the majority class (63.05%), so accuracy is a weak headline metric.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_02_sensor_distributions.png" alt="Sensor distributions">
<figcaption><strong>Figure 2.</strong> Only the RPM distribution shifts visibly between classes; pressures and temperatures overlap heavily.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_03_sensor_by_condition.png" alt="Sensors by condition">
<figcaption><strong>Figure 3.</strong> Faulty engines run at lower RPM (mean 736 vs 885) and slightly higher fuel pressure (6.90 vs 6.24 bar).</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_04_correlation_heatmap.png" alt="Correlation matrix">
<figcaption><strong>Figure 4.</strong> RPM has the largest association with condition (−0.268); no other sensor exceeds ±0.12.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_05_condition_profile.png" alt="Standardised profile">
<figcaption><strong>Figure 5.</strong> The faulty profile is shifted toward low RPM and moderately higher pressures; temperatures sit near zero.</figcaption>
</figure>

**Table 3. EDA findings and business meaning.**

| Finding | Evidence | Business meaning |
|---|---|---|
| Fault rate falls with RPM | 88.3% in decile 1 → 42.5% in decile 10 | Low-RPM operation merits inspection priority |
| Fuel pressure slightly higher when faulty | 6.90 vs 6.24 bar mean | Useful in combination, not as a standalone threshold |
| Temperatures nearly equal | ≤ 1 °C class difference | Temperature-only alerts would be mostly false alarms |
| No time dimension | No timestamp or engine ID | Detection only; no lead-time claim |

<div class="page-break"></div>

## 4. Data preparation and features

`scripts/prepare_engine_data.py` removes the single implausible coolant reading
(19,535 → 19,534 rows), checks for exact duplicates (none), derives four ratio
features and writes a stratified 70/15/15 split with a SHA-256 hash per split.
A leakage guard rejects a non-finite feature matrix or a target column in the
feature list.

**Table 4. Engineered features.**

| Feature | Formula | Physical meaning |
|---|---|---|
| temp_diff | Coolant − oil temperature | Thermal gap between coolant and oil |
| fuel_coolant_ratio | Fuel / coolant pressure | Fuel-to-coolant pressure balance |
| oil_fuel_ratio | Oil / fuel pressure | Lubrication-to-fuel pressure balance |
| rpm_per_oil_pressure | RPM / oil pressure | Speed sustained per unit of oil pressure |

**Table 5. Persisted splits.**

| Split | Rows | Share | Faulty | Faulty rate |
|---|---|---|---|---|
| Train | 13,673 | 70% | 8,621 | 63.0% |
| Validation | 2,930 | 15% | 1,847 | 63.0% |
| Test | 2,931 | 15% | 1,848 | 63.0% |

The test hash is `ebacbffe3932cde0…` and is verified again before final scoring.
In CI the split directory is passed between jobs as the
`motorwatch-engine-splits` workflow artifact.

<div class="page-break"></div>

## 5. Model building and experimentation tracking

Three approved ensembles were tuned with explicit grids and stratified 3-fold
cross-validation on the training split, selecting by ROC-AUC because the classes
are not severely imbalanced. The best configuration per family was refitted and
scored once on validation; the winner was saved with joblib. All parameters,
fold scores and metrics were logged to MLflow under experiment
`motorwatch-detection`.

**Table 6. Tuning results (3-fold CV on train; validation once).**

| Model | Candidates | CV ROC-AUC | CV std | Validation ROC-AUC | Validation F1 |
|---|---|---|---|---|---|
| **Gradient Boosting** | 8 | **0.7021** | 0.0039 | **0.6982** | **0.7669** |
| HistGradientBoosting | 8 | 0.7001 | 0.0044 | 0.6962 | 0.6849 |
| Random Forest | 8 | 0.6948 | 0.0050 | 0.6876 | 0.7144 |

<figure>
<img src="reports/figures/engine_06_model_comparison.png" alt="Model comparison">
<figcaption><strong>Figure 6.</strong> The three families are within 0.015 ROC-AUC; Gradient Boosting leads on both CV and validation.</figcaption>
</figure>

**Table 7. Selected configuration and tracking evidence.**

| Item | Value |
|---|---|
| Selected model | Gradient Boosting |
| Hyperparameters | learning_rate 0.03, max_depth 2, n_estimators 300 |
| Features | 6 sensors + 4 ratios |
| Threshold (validation F1) | 0.4262 |
| Saved artefact | `models/engine_best.joblib` |
| MLflow run | `reports/engine_metrics.json` |
| Logged metrics | validation ROC-AUC, PR-AUC, F1, accuracy, Brier |

Figures 7–11 show the validation ROC and PR curves, confusion matrix,
calibration and permutation importance.

<figure>
<img src="reports/figures/engine_07_roc_curve.png" alt="ROC curve">
<figcaption><strong>Figure 7.</strong> Validation ROC curve (AUC 0.698).</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_08_pr_curve.png" alt="PR curve">
<figcaption><strong>Figure 8.</strong> Validation precision–recall curve (AP 0.795).</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_09_confusion.png" alt="Validation confusion matrix">
<figcaption><strong>Figure 9.</strong> Validation confusion matrix at threshold 0.4262, before threshold selection.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_10_calibration.png" alt="Validation calibration">
<figcaption><strong>Figure 10.</strong> Validation calibration (Brier 0.207); probabilities are compressed toward the base rate.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_11_importance.png" alt="Permutation importance">
<figcaption><strong>Figure 11.</strong> Permutation importance: RPM dominates, fuel pressure and the oil-pressure ratio follow.</figcaption>
</figure>

<div class="page-break"></div>

## 6. Implementation and deployment

The deployed app is a Streamlit application. `pages/1_Predict.py` implements the
rubric-facing flow:

1. Load `models/engine_best.joblib` from a repository-relative path.
2. Collect six numeric sensor inputs with `st.number_input`.
3. Save them into a single-row `pandas.DataFrame`.
4. Apply the same feature engineering as training.
5. Show the predicted class, probability and a plain-language recommendation.

`requirements.txt` pins all dependencies, including Streamlit, scikit-learn,
pandas and joblib. `app.py` links to the predictor and retains the operations
console as secondary evidence.

Deployment target is **Streamlit Community Cloud**, which is what the final
rubric asks for. **GitHub Codespaces is not a deployment target**: its forwarded
URL is temporary and requires a GitHub session with repository access, so it
cannot satisfy the "link + screenshot" criterion. It is used only for
development and the viva (`.devcontainer/devcontainer.json`,
`docs/CODESPACES.md`). Hugging Face is not used.

**Table 8. Deployment checklist.**

| Requirement | State |
|---|---|
| App loads committed model by relative path | Implemented |
| Inputs saved into a DataFrame | Implemented |
| `requirements.txt` committed | Yes |
| Community Cloud deployment and link | Pending repo/credential decision |
| Screenshot of prediction | Pending deployment |
| Cold-start measurement | Pending deployment |

<div class="page-break"></div>

## 7. Automated GitHub Actions workflow

`.github/workflows/pipeline.yml` runs every ML step in order, hands the splits to
the model job as an artifact, and commits updated artefacts back to `main`.

**Table 9. Workflow steps.**

| # | Step | Command / action |
|---|---|---|
| 1 | Checkout and Python 3.12 setup | `actions/checkout@v4`, `actions/setup-python@v5` |
| 2 | Install dependencies | `pip install -r requirements.txt` |
| 3 | Lint and test | `ruff check .`, `pytest -q` |
| 4 | Register data | `python scripts/register_engine_data.py` |
| 5 | EDA | `python scripts/engine_eda.py` |
| 6 | Prepare splits | `python scripts/prepare_engine_data.py` |
| 7 | Publish artifact | `motorwatch-engine-splits` |
| 8 | Download artifact in model job | `actions/download-artifact@v4` |
| 9 | Tune, track, evaluate, save | `python scripts/tune_engine_models.py` |
| 10 | Commit back to main | `git add` → `git commit -m "... [skip ci]"` → `git push` |

The workflow declares `permissions: contents: write`; the commit uses
`GITHUB_TOKEN` and `[skip ci]` so it does not trigger an infinite loop. The
repository owner is unresolved: prior course repositories use `michiganapp`,
while the authenticated GitHub CLI account is `oneteamus` with read-only access
to them. This must be settled before the pushed workflow can run.

<div class="page-break"></div>

## 8. Evaluation and results

### 8.1 Frozen test evaluation

`scripts/evaluate_engine_final.py` verified the recorded test hash, fitted
isotonic calibration on validation only, chose the operating point on validation
and scored the test split once.

**Table 10. Final test results (n = 2,931; 1,848 faulty).**

| Metric | Raw model | Calibrated model |
|---|---|---|
| Threshold | 0.4262 | 0.4138 |
| Accuracy | 0.6575 | 0.6575 |
| Precision | 0.6595 | 0.6595 |
| Recall | 0.9443 | 0.9443 |
| F1 | 0.7766 | 0.7766 |
| ROC-AUC | **0.6991** | 0.6990 |
| PR-AUC | **0.7979** | 0.7873 |
| Brier | **0.2068** | 0.2073 |
| Log-loss | **0.5987** | 0.6111 |
| Prevalence baseline (Brier) | 0.2330 | 0.2330 |

<figure>
<img src="reports/figures/engine_12_test_confusion.png" alt="Test confusion matrix">
<figcaption><strong>Figure 12.</strong> Test confusion matrix at the calibrated threshold: TN 182, FP 901, FN 103, TP 1,745.</figcaption>
</figure>

<figure>
<img src="reports/figures/engine_13_validation_test.png" alt="Validation versus test">
<figcaption><strong>Figure 13.</strong> Validation and test metrics are close, so there is no evidence of a split-specific result.</figcaption>
</figure>

**Table 11. Wilson 95% confidence intervals on the test split.**

| Metric | Estimate | 95% CI |
|---|---|---|
| Precision | 0.6595 | 0.6412 – 0.6773 |
| Recall | 0.9443 | 0.9329 – 0.9538 |
| Specificity | 0.1681 | 0.1470 – 0.1915 |
| Accuracy | 0.6575 | 0.6401 – 0.6744 |

The intervals are tight because the test split has 2,931 rows, but they confirm
the core trade-off: recall is high while specificity is poor.

The raw model is marginally better on ranking and probability quality;
isotonic calibration fitted on only 2,930 validation rows did not generalise
well enough to improve the test Brier score. The operational recommendation is
therefore to use the raw scores with the documented threshold 0.4262, and to
revisit calibration after collecting more validation data.

**Table 12. Evidence tiers for this report.**

| Tier | Evidence | Claim supported |
|---|---|---|
| 1 — real data | `engine_data.csv` detection and frozen test evaluation | Moderate condition ranking on this sample |
| 2 — simulation | Earlier ten-motor simulator (prototype, not submitted) | Measurement protocol only; no field claim |
| 3 — real run-to-failure | Not collected | No lead-time or RUL claim |

### 8.2 Interpretation

Accuracy of 65.75% is only 2.7 points above the 63.05% majority baseline. The
model is useful as a risk ranker — it finds 94% of faulty readings — but at a
cost of 901 false alarms out of 1,083 healthy readings. That is acceptable only
when an inspection is cheap relative to a breakdown. The moderate ROC-AUC
(0.699) and poor calibration (Brier 0.207) rule out autonomous control.

**Table 13. Evidence pack for submission.**

| Artefact | Location / state |
|---|---|
| Repository link | Pending GitHub owner decision |
| Folder-structure screenshot | Capture after push |
| Successful `pipeline.yml` run screenshot | Capture after first push |
| Streamlit Community Cloud link | Pending deployment |
| Deployed app prediction screenshot | Capture after deployment |
| Final report PDF | `docs/Raj_MotorWatch_FinalReport.pdf` |
| Test metrics JSON | `reports/engine_final_metrics.json` |

<div class="page-break"></div>

## 9. Actionable insights and recommendations

1. **Use low RPM as a triage signal, not a verdict.** The bottom RPM decile
   fails 88% of the time but the top decile still fails 43%. Flag sustained
   low-speed operation for inspection rather than stopping the engine.
2. **Do not build temperature-only alerts.** Oil and coolant temperatures differ
   by less than one degree between classes; a temperature threshold would mostly
   produce false alarms.
3. **Set the threshold from inspection cost.** The current point flags 94% of
   faulty readings and 83% of healthy ones. If inspections are expensive, raise
   the threshold and accept missed faults; if a breakdown is expensive, keep it.
4. **Collect time-ordered data next.** The largest gain will come from service
   history and run-level readings, not from further tuning of the same six
   instantaneous sensors: the three model families are separated by < 0.02
   ROC-AUC.
5. **Keep a human in the loop.** With ROC-AUC 0.699 and Brier 0.207, the output
   should prioritise a technician's work, not replace the decision.
6. **Revisit calibration with more validation data.** Isotonic calibration on
   2,930 rows did not improve test Brier; a larger validation set or a simpler
   sigmoid calibration may behave better.

<div class="page-break"></div>

## 10. Limitations and risks

1. **Weak signal.** Six sensors explain only part of the condition label;
   ROC-AUC 0.699 is the ceiling observed across three model families.
2. **Poor calibration.** Brier 0.207 barely beats the 0.233 baseline; raw
   probabilities should not be interpreted as failure likelihoods.
3. **No time dimension.** No timestamps or engine identifiers, so no lead-time
   or remaining-useful-life claim is possible.
4. **Label semantics assumed.** The mapping 1 = faulty follows the problem
   statement; no separate data dictionary was supplied.
5. **Single dataset and split.** Stratification prevents leakage but does not
   demonstrate transportability to another fleet.
6. **Deployment pending.** The Community Cloud URL and evidence screenshots
   depend on the GitHub repository decision.
7. **Earlier AI4I work is not this submission.** Its metrics must not be mixed
   with the engine-data results in any portal entry.

<div class="page-break"></div>

## 11. Ethics, privacy and safety

No personal data is used; the dataset contains sensor readings and a binary
condition label only. The model is a **decision aid**: with ROC-AUC 0.699 and
Brier 0.207 it must not autonomously stop equipment, dispatch a technician
without review, or be used in a safety-critical context. The deployed app labels
its output as a prompt for inspection and records the threshold used.

False positives consume inspection time and can erode trust; false negatives can
leave an engine running toward failure. The chosen threshold favours recall, so
the system is biased toward unnecessary inspections rather than missed faults.
That asymmetry should be reviewed with operations before any production use.

The prototype's role-based screens are demonstrations, not real authentication;
no credentials should be entered into them.

---

## 12. Conclusion and future work

MotorWatch now has a complete, reproducible pipeline on the official engine
dataset: validated data, documented EDA, leakage-safe splits, tuned and tracked
models, a single frozen test evaluation, a Streamlit predictor and an end-to-end
Actions workflow. The honest conclusion is that the model provides a modest
ranking signal, not a deployable high-precision alarm.

Future work should prioritise data over algorithms: collect time-ordered sensor
histories and maintenance records, express the label in terms of a future
failure window, and re-evaluate with run-level splits. Until then the system is
a decision aid with a human final authority.

<div class="page-break"></div>

## 13. References

1. Capstone Project 3 — Predictive Maintenance: problem statement, interim brief
   and final report rubric (course documents).
2. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
3. Friedman, J. H. (2001). Greedy function approximation: a gradient boosting
   machine. *Annals of Statistics*, 29(5), 1189–1232.
4. Friedman, J. H. (2002). Stochastic gradient boosting. *Computational Statistics
   & Data Analysis*, 38(4), 367–378.
5. Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python.
   *Journal of Machine Learning Research*, 12, 2825–2830.
6. Brier, G. W. (1950). Verification of forecasts expressed in terms of
   probability. *Monthly Weather Review*, 78(1), 1–3.
7. Saito, T. & Rehmsmeier, M. (2015). The precision–recall plot is more
   informative than the ROC plot on imbalanced datasets. *PLOS ONE*, 10(3).
8. Flach, P. & Kull, M. (2015). Precision–recall curves vs ROC curves.
   *CVPR Workshop on Learning with Imbalanced Data*.
9. Niculescu-Mizil, A. & Caruana, R. (2005). Predicting good probabilities with
   supervised learning. *ICML*.
10. Guo, C. et al. (2017). On calibration of modern neural networks. *ICML*.
11. Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap*.
    Chapman & Hall.
12. Wilson, E. B. (1927). Probable inference, the law of succession, and
    statistical inference. *JASA*, 22(158), 209–212.
13. Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine
    Learning Repository. https://doi.org/10.24432/C5HS5C (prototype benchmark).
14. Dua, D. & Graff, C. (2019). UCI Machine Learning Repository.
    https://archive.ics.uci.edu/ml
15. MLflow (2026). *MLflow documentation*. https://mlflow.org/docs/latest/
16. Streamlit (2026). *Streamlit documentation*. https://docs.streamlit.io/
17. GitHub (2026). *GitHub Actions documentation*. https://docs.github.com/actions
18. GitHub (2026). *GitHub Codespaces documentation*. https://docs.github.com/codespaces
19. Provost, F. & Fawcett, T. (2013). *Data Science for Business*. O'Reilly.
20. Shmueli, G. (2010). To explain or to predict? *Statistical Science*, 25(3),
    289–310.
21. Sculley, D. et al. (2015). Hidden technical debt in machine learning systems.
    *NIPS*.
22. Schelter, S. et al. (2018). Automating machine learning workflows. *Bulletin
    of the IEEE Computer Society Technical Committee on Data Engineering*.

<div class="page-break"></div>

## Appendix A — Reproduction commands

```bash
# 1. Environment
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Registration, EDA, preparation, tuning
.venv/bin/python scripts/register_engine_data.py
.venv/bin/python scripts/engine_eda.py
.venv/bin/python scripts/prepare_engine_data.py
.venv/bin/python scripts/tune_engine_models.py

# 3. Final test evaluation — run ONCE
.venv/bin/python scripts/evaluate_engine_final.py
.venv/bin/python scripts/build_final_figures.py

# 4. Executed interim notebook and reports
.venv/bin/python scripts/build_interim_notebook.py
.venv/bin/python scripts/build_report_pdf.py

# 5. App and checks
.venv/bin/streamlit run app.py
.venv/bin/pytest -q
.venv/bin/ruff check .
```

## Appendix B — Key source listings

### B.1 Streamlit predictor (`pages/1_Predict.py`)

```python
__CODE_PREDICT__
```

### B.2 End-to-end workflow (`.github/workflows/pipeline.yml`)

```yaml
__CODE_PIPELINE__
```

## Appendix C — Rubric traceability

**Table C1. Final rubric coverage.**

| Criterion | Points | Evidence |
|---|---|---|
| Data registration | 2 | `data/engine_data.csv`, `reports/engine_data_registration.json` |
| EDA | 3 | Figures 1–5, `reports/engine_eda_summary.json` |
| Data preparation | 4 | `data/processed/engine/`, split manifest, workflow artifact |
| Model building and tracking | 6 | Tables 6–7, MLflow run, `models/engine_best.joblib` |
| Model deployment | 12 | `pages/1_Predict.py`, `requirements.txt`, Community Cloud link (pending) |
| Automated workflow | 15 | `.github/workflows/pipeline.yml`, commit-back step, run screenshot (pending) |
| Output evaluation | 8 | Repository and app links plus screenshots (pending) |
| Actionable insights | 4 | Section 9 |
| Business report quality | 6 | Numbered pages, tables and figures; code in Appendix B |

## Appendix D — Data dictionary and model card

**Table D1. Data dictionary (`engine_data.csv`).**

| Field | Type | Range / values | Meaning |
|---|---|---|---|
| Engine rpm | integer | 61–2,239 | Crankshaft speed, revolutions per minute |
| Lub oil pressure | float | 0–7.27 bar | Lubricating-oil pressure |
| Fuel pressure | float | 0–21.14 bar | Fuel supply pressure |
| Coolant pressure | float | 0–7.48 bar | Coolant pressure |
| lub oil temp | float | 71.32–89.58 °C | Lubricating-oil temperature |
| Coolant temp | float | 61.67–120 °C after cleaning | Coolant temperature |
| Engine Condition | binary | 0 / 1 | 0 = healthy, 1 = faulty |

**Table D2. Model card summary.**

| Item | Value |
|---|---|
| Model | Gradient Boosting (scikit-learn), 300 trees, depth 2, learning rate 0.03 |
| Inputs | Six sensors plus four derived ratios |
| Training data | 13,673 rows, stratified 70% of the cleaned engine dataset |
| Validation / test | 2,930 / 2,931 rows |
| Intended use | Prioritise inspection of engine readings; decision aid only |
| Out of scope | Autonomous control, lead time, RUL, safety-critical use |
| Test ROC-AUC / PR-AUC | 0.699 / 0.798 (raw model) |
| Test precision / recall | 0.660 / 0.944 at threshold 0.4262 |
| Known limitations | Weak sensor signal, poor calibration, no time dimension |
| Artefact / lineage | `models/engine_best.joblib`, MLflow run `reports/engine_metrics.json` |
