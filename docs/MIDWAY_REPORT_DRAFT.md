# MotorWatch — Midway Report (working draft)

**Subtitle:** A reproducible predictive-maintenance pipeline with detection,
simulated early warning and MLOps
**Assumed due:** Mon 14 Dec 2026 · **Status:** draft at end of Week 3
**Word count:** ~3,100 (excluding tables and references)
**Evidence rule:** every numeric claim below is traceable to `reports/metrics.json`,
`reports/simulation_metrics.json`, `reports/eda_summary.json` or a committed figure.

> Before submission: fill the title-page fields marked `[TO FILL]`, map headings to
> the official course template/rubric, and replace the assumed date with the
> confirmed one. The AI4I test split has **not** been opened; no test-set results
> are reported here.

---

## Title page (fill before submission)

- **Author:** [TO FILL — name, programme, cohort]
- **Mentor:** [TO FILL]
- **Date:** [TO FILL — confirm against the course calendar; assumed 14 Dec 2026]
- **Repository:** https://github.com/michiganapp/motorwatch
- **Deployed app:** https://motorwatch-4nfu79jnnwa3jtzdn8uv3h.streamlit.app
- **Declaration:** [TO FILL — original work statement required by the course]

---

## Abstract

Unplanned motor failures disrupt assembly lines and are costly to diagnose.
MotorWatch is a reviewer-facing predictive-maintenance proof of concept that
(1) detects machine failure from sensor readings, (2) demonstrates an early-warning
protocol on a reproducible ten-motor replay, and (3) exposes the operational path
from streaming data to alerts, audit and controlled retraining. Detection uses the
public AI4I 2020 dataset (10,000 readings, 3.39% failures, five failure modes).
Because AI4I has no time dimension, early warning is evaluated on a documented
simulator whose fault rules follow the dataset's generative conditions; those
results are labelled **Tier 2 — simulation**, never field-validated prediction.

At the midway point, the calibrated detector reaches validation PR-AUC **0.925**,
ROC-AUC **0.990**, precision **1.000** and recall **0.863** at a threshold of
**0.658** chosen for a recall target of 0.80. SHAP attributes the highest
importance to tool wear, rotational speed and temperature difference. The
simulator produces 320,000 deterministic readings with known degradation onset
and rule-defined failure; a trailing-window model detects **81 of 83** held-out
simulated failures inside a one-hour warning window, with a median in-window
lead of **60 minutes** and **0.0085** false alerts per motor-hour. The AI4I test
split remains frozen for final evaluation. Every claim in this report names its
evidence tier.

---

## 1. Introduction and objectives

Unplanned equipment failure causes downtime, expedited parts and safety risk.
Condition monitoring promises to act before failure, but a classifier that says
"this reading is a failure" is not the same as a system that says "this motor
will fail in an hour". The first question can be answered with a static table of
independent readings; the second requires time, repeat runs and a measured lead
time. Conflating the two is the central trap in predictive-maintenance coursework
using AI4I 2020.

MotorWatch addresses four objectives:

- **O1 — Detection.** Build a calibrated failure detector on AI4I with an explicit,
  cost-sensitive operating point (Tier 1).
- **O2 — Early warning.** Build a documented ten-motor simulator and evaluate
  lead time and false alerts on held-out simulated runs (Tier 2).
- **O3 — Operations.** Provide an interactive operations console with model cards,
  alerts, audit and MLOps surfaces, clearly separating live artefacts from mocks.
- **O4 — Trust.** Keep every claim traceable to a metric key or committed figure,
  with evidence tiers and stated limitations.

**Scope.** Ten virtual motors, AI4I tabular readings, Python/Streamlit, a
deterministic replay simulator and local MLflow. **Out of scope:** real hardware,
safety certification, remaining-useful-life claims on AI4I, and any claim that
Tier 2 results are field-validated.

**Contributions so far.** (a) A tiered evidence design that prevents early-warning
claims from leaking from simulation into the real-data section; (b) a reproducible
simulator with failure rules copied from AI4I's documentation and ground truth
kept outside the model inputs; (c) an operational dashboard that reads the real
model artefacts while labelling its live tiles as simulated.

---

## 2. Related work

Work in this area falls into four strands.

**Condition monitoring and the AI4I dataset.** Matzka's AI4I 2020 dataset provides
10,000 labelled readings with five documented failure modes and is widely used as
a teaching benchmark. Its sensor rules are deterministic, which makes high model
scores expected but limits external validity.

**Imbalanced failure classification.** Failure prevalence of 3.39% makes accuracy
misleading; precision–recall AUC, recall at a precision floor and Brier score are
the appropriate measures. Tree ensembles (random forest, histogram gradient
boosting) are strong baselines because they capture the rule interactions without
heavy preprocessing. Calibration (Platt scaling, isotonic regression) is needed
before a score can be treated as a probability.

**MLOps and model lifecycle.** Reproducible splits, model cards, experiment
tracking and drift monitoring are necessary for a model to survive beyond a
notebook. MLflow records parameters, metrics and artifacts; a model card records
data provenance, evaluation protocol and limitations.

**LLM/agentic explanation layers.** Agent-generated summaries can help operators,
but introducing an LLM creates hallucination and grounding risks. A deterministic
policy layer should decide actions, with the language model restricted to
evidence-only explanation and a template fallback.

**Gap.** Most student work reports a classifier alone, without an alert policy,
lead-time measurement, audit trail or explicit evidence tiers. MotorWatch
addresses that gap at proof-of-concept scale, while stating plainly which parts
are synthetic.

---

## 3. Data

**Source and licence.** AI4I 2020 Predictive Maintenance Dataset, UCI Machine
Learning Repository, CC BY 4.0 (Matzka, 2020). Data hash and split UDI hashes are
recorded in the model card and split manifest.

**Table 1 — Dataset summary** (`reports/eda_summary.json`)

| Property | Value |
|---|---|
| Rows / columns | 10,000 / 14 |
| Missing values | 0 |
| Failures | 339 (3.39%, ratio 1:28) |
| Failure modes | TWF 46 · HDF 115 · PWF 95 · OSF 98 · RNF 19 |
| Machine types | L 6,000 · M 2,997 · H 1,003 |
| Air temperature | 295.3–304.5 K (mean 300.0) |
| Process temperature | 305.7–313.8 K (mean 310.01) |
| Rotational speed | 1,168–2,886 rpm (mean 1,538.8) |
| Torque | 3.8–76.6 Nm (mean 40.0) |
| Tool wear | 0–253 min (mean 108.0) |

Failure modes can co-occur, so mode counts do not sum to 339. Figures 1–5 in
`reports/figures/01_class_balance.png` through `05_machine_types.png` show class
balance, sensor distributions, correlations, mode counts and type counts.

**The three consequences that shape the whole design.**

1. **No timestamp column.** Leading indicators cannot be measured on AI4I.
2. **All 10,000 Product IDs are unique.** No machine-level or run-level group split
   is possible; the split is stratified row-wise with seed 42.
3. **Labels are generated from deterministic rules on the same five sensors.**
   Strong detection scores reflect those rules, not field performance.

**Split.** 70/15/15 = 7,000 / 1,500 / 1,500 rows, with 237 / 51 / 51 failures.
Disjointness is asserted by UDI hash. Calibration method, decision threshold and
critical band are chosen on validation only; the test split is frozen until the
final report.

---

## 4. Methodology and architecture

**Offline build** (`scripts/build_all.py`): load → validate → split → EDA →
calibrate and explain the detector → simulate campaigns → train and evaluate the
early-warning model. One command regenerates all artefacts; `--skip-eda` and
`--skip-sim` allow faster iteration.

**Online process** (`app.py`): a Streamlit console with ten motor tiles, sensor
charts, an alert log, drift/retraining panels, an audit trail and an admin
surface. Live tiles are explicitly simulated; the model panels read the real
JSON metrics and committed figures.

**Detection pipeline.** Thirteen input features: five raw sensors, five derived
quantities (temperature difference, mechanical power, wear×torque, rpm×torque,
wear ratio) and three type dummies. Four candidate families (dummy, logistic
regression, random forest, histogram gradient boosting) are compared by 5-fold
cross-validation on the training split for context. For the final choice we
fit six variants — each of RF and HGB, uncalibrated, sigmoid and isotonic — and
select on validation by highest PR-AUC, then lower Brier, then simpler model.
The operating threshold is the lowest threshold meeting a recall target of 0.80
at the best precision; the critical band is a high-precision escalation band.

**Simulator.** Ten motors, five-minute steps, 2,000 ticks per run. Each run has
spaced degradation episodes in one of four modes (TWF, HDF, PWF, OSF). A failure
occurs when the stream first crosses the documented AI4I rule for that mode;
RNF is excluded because it is random by definition. Short nuisance spikes are
sensor-only excursions and are not failures. Ground truth (onset and failure
ticks) is stored in a separate event table and never used as a model feature.
Determinism is guaranteed by seeding each run from `(seed, split, index)` and is
covered by tests.

**Early-warning design.** Thirty-three features: the instantaneous detector
features plus per-sensor rolling mean (6, 12), rolling standard deviation (12)
and 12-tick delta. The label is "failure within the next 12 ticks (60 simulated
minutes)". The first 12 ticks of each motor-run are warm-up and dropped. Runs are
split 12/2/2 into train/validation/test, so overlapping windows cannot cross the
split boundary. A detection counts only inside the final hour before a failure;
alerts outside every such window are false alarms.

**Leakage controls.** Forbidden columns (identifiers, target, failure-mode flags)
are asserted absent from feature matrices. The scaler in the logistic pipeline is
fit inside the fold. The simulator's event table is joined only during
evaluation. The AI4I test split is never read by a training or selection script.

**Metrics.** PR-AUC (ranking under imbalance), ROC-AUC, precision, recall, F1,
Brier and log-loss (probability quality); lead time, in-window detection rate and
false alerts per motor-hour (Tier 2); git SHA, data SHA-256, MLflow run ID
(reproducibility).

---

## 5. Preliminary results

### 5.1 Detection — Tier 1, validation only

**Table 2 — Candidate comparison** (`reports/metrics.json:calibration.candidates`)

| Candidate | PR-AUC | Brier | Log-loss |
|---|---|---|---|
| Random Forest | 0.8811 | 0.0097 | 0.0441 |
| Random Forest + sigmoid | 0.8778 | 0.0091 | 0.0398 |
| Random Forest + isotonic | 0.8555 | 0.0091 | 0.0504 |
| HistGradientBoosting | 0.9244 | 0.0070 | 0.0329 |
| HistGradientBoosting + sigmoid | 0.9217 | 0.0058 | 0.0291 |
| **HistGradientBoosting + isotonic (selected)** | **0.9251** | **0.0054** | **0.0260** |

Repeated 5-fold CV on training slightly favoured RF (PR-AUC 0.883 ± 0.046 vs
HGB 0.872 ± 0.057). Validation favours HGB clearly, and calibration quality is
best for HGB + isotonic, so the selection is documented as a validation decision
with the CV uncertainty reported alongside it.

**Table 3 — Selected model at the validation operating point**

| Metric | Value |
|---|---|
| Threshold / target recall | 0.658 / 0.80 |
| PR-AUC / ROC-AUC | 0.925 / 0.990 |
| Precision / recall / F1 | 1.000 / 0.863 / 0.926 |
| Brier / log-loss | 0.0054 / 0.0260 |
| Confusion matrix | TN 1,449 · FP 0 · FN 7 · TP 44 |
| Critical band | 0.992 |

Figures 6–8 are `reports/figures/06_pr_curve_validation.png`,
`07_confusion_matrix_validation.png` and `11_shap_summary.png`. SHAP's top features
are tool wear, rotational speed, temperature difference and torque. Permutation
importance ranks speed and temperature difference first; both agree on the
feature family, but the measures answer different questions (attribution versus
predictive damage).

**No test-set metrics are reported at midway.** The 1,500-row AI4I test split
remains sealed for the final report. Validation has only 51 positives, so a
single reading moves recall by about two percentage points.

### 5.2 Early warning — Tier 2, simulated campaigns only

**Table 4 — Held-out simulated runs (83 failures)**

| Metric | Early-warning model | Instantaneous detector |
|---|---|---|
| Detected inside the 1-hour window | 81 / 83 (97.6%) | 45 / 83 (54.2%) |
| Median lead time | 60 min | 15 min |
| Share with ≥ 30 min lead | 93.8% | 42.2% |
| False alerts per motor-hour | 0.0085 | 0.0165 |
| Row-level PR-AUC | 0.921 | 0.254 |

The warning model uses 33 trailing-window features and a validation threshold of
0.923. The detector baseline is the Week 2 calibrated detector applied zero-shot
to simulated readings. The median lead of 60 minutes is a ceiling effect: the
evaluation window is one hour, so any alert raised at or before the window start
is credited with 60 minutes. The generated failures are rule-defined, and the
generator sets the difficulty; these numbers measure the protocol, not plant
performance.

Figures 9–11 are `reports/figures/14_simulation_health_trace.png` (health, score
and alert around one failure), `15_lead_time_comparison.png` and
`16_warning_pr_curve.png`.

---

## 6. Prototype

The Streamlit console (`app.py`, `assets/styles.css`) follows the reviewed HTML
prototype: dark operations theme, attention banner, ten motor cards, per-motor
analytics with risk gauge and sensor charts, a sensor-log table with CSV export,
an alert log with acknowledge controls, an agent-activity panel, an audit trail
and an admin user-management surface. Query parameters support drill-down
(`?motor=M-03`).

**What is real at midway:** the calibrated detection metrics, its PR/calibration/
SHAP figures, the model card JSON, the MLflow run ID, and the early-warning
metrics and figures. **What is mocked:** live motor tiles, alert events, agent
text, users and audit rows; these come from `src/ui/mock_data.py` and are labelled
as simulated in the banner and walkthrough. Authentication, persistence and
agent execution are planned for Weeks 5–6.

**Known limitations.** Streamlit Community Cloud sleeps idle apps; browser audio
is unreliable; ephemeral storage means audit and model artefacts need a managed
store before deployment.

---

## 7. Evaluation plan

**Table 5 — Success criteria (status at midway)**

| Criterion | Target | Tier | Evidence | Status |
|---|---|---|---|---|
| Detection PR-AUC (test) | ≥ 0.80 | 1 | `reports/metrics.json` | Pending — test frozen |
| Recall at precision ≥ 0.60 (test) | ≥ 0.80 | 1 | `reports/metrics.json` | Pending |
| Brier (test) | ≤ 0.02 | 1 | `reports/metrics.json` | Pending |
| Failures detected in warning window (simulated test) | ≥ 80% | 2 | `reports/simulation_metrics.json` | Met, 97.6% (Tier 2) |
| Median simulated lead | ≥ 30 min | 2 | `reports/simulation_metrics.json` | Met, 60 min (Tier 2) |
| False alerts per motor-day | ≤ 2 | 2 | `reports/simulation_metrics.json` | Met, 0.20 (Tier 2) |
| Scoring latency p95 | ≤ 150 ms | E | measurement harness | Not measured |
| Cold start ≤ 60 s | ≤ 60 s | E | deployment log | Not deployed |
| Agent outputs schema-valid | 100% | E | agent harness | Not built |
| Reviewer completes 8-step demo | yes | E | demo checklist | Not run |

**Threats to validity.** The simulator is written by the same author who
interprets its results; rule-generated labels make both tasks easier than field
data; AI4I is a single dataset with 51 positive validation readings; the
instantaneous baseline is zero-shot against the simulator; the demo uses mock
authentication.

---

## 8. Risks and mitigations

| Risk | Impact | Mitigation | Trigger |
|---|---|---|---|
| Early-warning result read as field-validated | High | Tier column on every claim; abstract and limitations state synthetic origin | Any report draft without tier labels |
| Test-set leakage through tuning | High | Freeze split, assert disjointness, selection only on validation | Any metric key containing `test` before final week |
| Simulator too easy | Medium | Use documented rules, nuisance spikes, held-out runs, report baseline comparison | Warning PR-AUC near 1.0 without baseline |
| Small positive validation count | Medium | Report Brier/log-loss and uncertainty; keep test sealed | Recall shifts with one reading |
| Deployment sleeps / loses state | Medium | Community Cloud first, SQLite + Parquet exports; VPS only if always-on required | Cold start > 60 s |
| Agent hallucination | Medium | Evidence-only prompts, schema validation, deterministic policy, template fallback | Any unsupported claim in agent output |

---

## 9. Timeline and next steps

- **Week 4 —** operations dashboard, alert policy and public deployment.
- **Week 5 —** LangGraph explanation layer, drift/PSI, gated retraining, audit
  persistence and role enforcement.
- **Week 6 —** final AI4I test-set evaluation, full report, recorded demo.

**Decisions still needed from the mentor:** official report dates, hosting choice,
permission to use an LLM for explanations, and whether email notifications are
required. They are tracked in `06_DECISION_LOG.md` and block only Week 5 scope,
not the current build.

---

## References

1. Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
2. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
3. Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
4. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
5. Zadrozny, B. & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *KDD*.
6. Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
7. Mitchell, M., Wu, S., Zaldivar, A. et al. (2019). Model cards for model reporting. *FAT\**.
8. Sculley, D., Holt, G., Golovin, D. et al. (2015). Hidden technical debt in machine learning systems. *NeurIPS*.
9. Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR*, 12, 2825–2830.
10. MLflow (2026). *MLflow documentation — tracking, models and model registry*. https://mlflow.org/docs/latest/
11. Streamlit (2026). *Streamlit documentation*. https://docs.streamlit.io/
12. Saxena, A., Goebel, K., Simon, D. & Saha, Z. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *IEEE International Conference on Prognostics and Health Management*.

> Verify citation details against the official course style before submission; the
> readings in references 2–12 support the methods section, not the results.

---

## Appendix A — Evidence index

| Evidence | File |
|---|---|
| Dataset summary and EDA | `reports/eda_summary.json`, `reports/figures/01–05_*.png` |
| Detection candidates, calibration, threshold, SHAP | `reports/metrics.json`, `reports/figures/06–13_*.png` |
| Detection model card | `models/model_card.json` |
| MLflow tracking | `mlflow.db`, `reports/metrics.json:mlflow_run_id` |
| Simulator configuration and events | `reports/simulation_metrics.json:simulator`, `data/processed/simulated_events.parquet` |
| Early-warning metrics and figures | `reports/simulation_metrics.json`, `reports/figures/14–16_*.png` |
| Early-warning model card | `models/early_warning_card.json` |
| Claim → evidence → tier | `reports/claims.md` |
| Week summaries | `reports/week1_summary.md`, `reports/week2_summary.md`, `reports/week3_summary.md` |
