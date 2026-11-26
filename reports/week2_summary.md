# Week 2 Summary — Calibration, Operating Point and SHAP

**Build date:** 24 Nov 2026
**Command:** `.venv/bin/python scripts/build_all.py`
**Status:** Week 2 complete · test set untouched
**Evidence tier:** Tier 1 (real AI4I data, detection only)
**MLflow run (this build):** `5f001efa5aea4c1c8d6dfaada3832d09` (a new run ID is created on each build)

---

## 1. What changed from Week 1

| Week 1 | Week 2 |
|---|---|
| Four uncalibrated baselines compared by CV | Same baselines kept as context |
| Random Forest selected at threshold 0.50 | HGB + isotonic selected on validation |
| Recall 0.745 at 0.50 | Recall 0.863 at 0.658, precision 1.000 |
| No probability calibration | Isotonic calibration (5-fold internal CV) |
| No explanations | SHAP global + local top-3 |
| No experiment tracking | Local MLflow run with artifacts |
| Model card v0.1.0 | Model card v0.2.0 with data hash and protocol |

Week 1 is preserved in git history and in `reports/week1_summary.md`; the Week 1
uncalibrated Random Forest artifact stays untouched at
`models/detection_baseline.joblib` for comparison, and the calibrated model is
written separately to `models/detection_calibrated.joblib`.

---

## 2. Calibration comparison (validation)

All candidates were fitted on the training split. Calibration uses 5-fold
internal CV inside the training split; validation is only used to choose.

| Candidate | PR-AUC | Brier | Log-loss |
|---|---|---|---|
| Random Forest | 0.8811 | 0.0097 | 0.0441 |
| Random Forest + sigmoid | 0.8778 | 0.0091 | 0.0398 |
| Random Forest + isotonic | 0.8555 | 0.0091 | 0.0504 |
| HistGradientBoosting | 0.9244 | 0.0070 | 0.0329 |
| HistGradientBoosting + sigmoid | 0.9217 | 0.0058 | 0.0291 |
| **HistGradientBoosting + isotonic** | **0.9251** | **0.0054** | **0.0260** |

**Selection rule:** highest validation PR-AUC, then lower Brier, then simpler
model. HGB + isotonic wins on all three calibration-quality measures.

**Why HGB rather than the Week 1 Random Forest?** Repeated 5-fold CV on training
slightly favoured RF (PR-AUC 0.883 vs 0.872), but the gap is within one standard
deviation. On validation, HGB is clearly better (0.924 vs 0.881) and calibrates
better. We select on validation and report the uncertainty; the test split will
provide the unbiased estimate.

---

## 3. Operating point (validation)

Threshold selected as the lowest threshold that reaches **recall ≥ 0.80** at the
best precision.

| Property | Value |
|---|---|
| Decision / warning threshold | **0.658** |
| Target recall | 0.80 |
| Validation precision | **1.000** |
| Validation recall | **0.863** |
| Validation F1 | **0.926** |
| ROC-AUC | 0.990 |
| Brier | 0.0054 |
| Log-loss | 0.0260 |
| Critical band threshold | **0.992** |

**Confusion matrix (validation, n = 1,500):**

| | Predicted healthy | Predicted failure |
|---|---|---|
| **Actual healthy** | 1,449 (TN) | 0 (FP) |
| **Actual failure** | 7 (FN) | 44 (TP) |

The critical band (0.992) is deliberately conservative: high precision, low
recall. It is an escalation band, not a second detector.

---

## 4. SHAP explanations

SHAP is computed with `TreeExplainer` on a HistGradientBoosting estimator refit
on the full training split. Values are in log-odds space.

### 4.1 Global importance (mean |SHAP|)

| Rank | Feature | Mean |SHAP| |
|---|---|---|---|
| 1 | Tool wear [min] | 0.608 |
| 2 | Rotational speed [rpm] | 0.599 |
| 3 | temp_diff_k | 0.501 |
| 4 | Torque [Nm] | 0.356 |
| 5 | Process temperature [K] | 0.352 |
| 6 | power_w | 0.330 |
| 7 | wear_torque | 0.313 |
| 8 | Air temperature [K] | 0.225 |
| 9 | type_M | 0.115 |
| 10 | type_L | 0.063 |

`wear_ratio` and `rpm_torque` receive zero SHAP attribution in this model: they
are redundant combinations of features the trees already split on. This is a
useful negative result, not a bug.

### 4.2 Example explanations (top-3)

| Reading | Context | Top-3 contributions |
|---|---|---|
| Validation row 58 | Highest-risk reading | `power_w` 9,049 W (+11.67), torque 68.2 Nm (+4.25), speed 1,267 rpm (+1.34) |
| Validation row 269 | False negative at 0.658 | tool wear 222 min (+2.65), torque 47.9 Nm (+0.89), wear×torque (+0.77) |
| Validation row 41 | Lowest-risk reading | process temp 308.7 K (−0.75), air temp 298.0 K (−0.54), power 7,784 W (−0.51) |

The false-negative example is included on purpose: it shows the model missing a
worn tool whose other signals stayed benign. That is the honest failure mode to
discuss in the report.

---

## 5. MLflow

- Tracking store: `mlflow.db` (SQLite, git-ignored).
- Experiment: `motorwatch-detection`.
- Run: `5f001efa5aea4c1c8d6dfaada3832d09` (example from the build in
  `reports/metrics.json`; every build creates a new run).
- Logged params: selected model, calibration, thresholds, target recall, seed.
- Logged metrics: PR-AUC, ROC-AUC, precision, recall, F1, Brier, log-loss.
- Logged artifacts: calibrated model, model card, metrics JSON, eight figures.

Inspect with:

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## 6. Figures produced

| Figure | File |
|---|---|
| PR curves (selected family) | `reports/figures/06_pr_curve_validation.png` |
| Confusion matrix at 0.658 | `reports/figures/07_confusion_matrix_validation.png` |
| Permutation importance | `reports/figures/08_feature_importance.png` |
| CV model comparison | `reports/figures/09_model_comparison.png` |
| Reliability + score distribution | `reports/figures/10_calibration_validation.png` |
| SHAP global importance | `reports/figures/11_shap_summary.png` |
| SHAP local explanation | `reports/figures/12_shap_local_example.png` |
| Threshold trade-off | `reports/figures/13_threshold_tradeoff.png` |

---

## 7. Interpretation and limitations

- **Validation was used for selection.** Calibration method, threshold and
  critical band are all chosen on the 1,500-row validation split (51 positives).
  The reported 1.000 precision / 0.863 recall is therefore optimistic; the test
  split is the unbiased estimate and is still frozen.
- **Small positive count.** Calibration quality is estimated from 51 failures.
  A single reading moves recall by ~2 percentage points.
- **AI4I labels are deterministic.** The strong scores reflect the dataset's
  generative rules on the same five sensors, not field performance.
- **SHAP explains the model, not the machine.** It attributes the model's score
  to measured features; it does not establish a physical root cause.
- **Permutation importance and SHAP disagree in ranking.** Both agree on the
  important family (speed, tool wear, temperature difference, torque), but
  permutation importance measures predictive damage while SHAP measures
  attribution. Report both, explain the difference.

---

## 8. Week 3 actions

1. Build the documented ten-motor replay simulator (5-minute steps, 12-tick
   early-warning horizon).
2. Define onset, warning and failure events outside the scorer.
3. Train an early-warning model on simulated pre-failure windows.
4. Evaluate lead time, false-alert rate and missed failures.
5. Draft the midway report using Week 1–3 evidence.
6. Connect the calibrated detector to the simulator scorer.

---

## 9. Reproduce

```bash
.venv/bin/python scripts/build_all.py
.venv/bin/pytest -q
.venv/bin/ruff check .
```

Artifacts: `reports/metrics.json`, `models/model_card.json`,
`models/detection_calibrated.joblib`, `mlflow.db`.
