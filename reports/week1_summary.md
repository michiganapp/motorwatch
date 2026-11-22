# Week 1 Summary — Data, Splits and Detection Baselines

**Build date:** 22 Nov 2026
**Command:** `.venv/bin/python scripts/build_all.py`
**Status:** Week 1 complete · test set untouched
**Evidence tier:** Tier 1 (real AI4I data)

---

## 1. Dataset

| Property | Value |
|---|---|
| Source | AI4I 2020 Predictive Maintenance Dataset (UCI, ID 601) |
| Licence | CC BY 4.0 |
| Rows | 10,000 |
| Columns | 14 |
| Failures | 339 (3.39%) |
| Missing values | 0 |
| Machine types | L 6,000 · M 2,997 · H 1,003 |
| Failure modes | TWF 46 · HDF 115 · PWF 95 · OSF 98 · RNF 19 |
| Timestamps | **None** |
| Unique Product IDs | 10,000 (no reusable machine ID) |

**Consequence:** the dataset supports failure **detection**, not validated future
failure timing. Early warning is evaluated separately on the simulator (Tier 2).

---

## 2. Splits

Stratified random 70/15/15, seed 42.

| Split | Rows | Failures | Failure rate | UDI SHA-256 (first 12) |
|---|---|---|---|---|
| Train | 7,000 | 237 | 3.39% | see `data/processed/split_manifest.json` |
| Validation | 1,500 | 51 | 3.40% | see manifest |
| Test | 1,500 | 51 | 3.40% | see manifest |

Leakage controls:

- train/validation/test UDI sets are disjoint (tested);
- scalers are fitted inside the CV pipeline on training folds only;
- target, failure-mode, UDI and Product ID columns are excluded from features (tested);
- the test split is frozen for final evaluation.

---

## 3. Detection baselines

Features: five raw sensors + `temp_diff_k`, `power_w`, `wear_torque`, `rpm_torque`,
`wear_ratio`, and machine-type one-hot (`type_L/M/H`).

### 3.1 Five-fold cross-validation (training split)

| Model | PR-AUC | ROC-AUC | F1 | Brier |
|---|---|---|---|---|
| Dummy (prior) | 0.034 ± 0.000 | 0.500 ± 0.000 | 0.000 | 0.033 |
| Logistic Regression | 0.476 ± 0.052 | 0.889 ± 0.024 | 0.276 | 0.105 |
| **Random Forest** | **0.880 ± 0.046** | **0.977 ± 0.011** | **0.848** | **0.010** |
| HistGradientBoosting | 0.872 ± 0.044 | 0.976 ± 0.012 | 0.839 | 0.009 |

### 3.2 Validation metrics at threshold 0.5

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|
| Dummy (prior) | 0.034 | 0.500 | 0.000 | 0.000 | 0.000 | 0.033 |
| Logistic Regression | 0.356 | 0.889 | 0.170 | 0.784 | 0.279 | 0.105 |
| **Random Forest (selected)** | **0.881** | **0.981** | **0.927** | **0.745** | **0.826** | **0.010** |
| HistGradientBoosting | 0.924 | 0.985 | 0.880 | 0.863 | 0.871 | 0.009 |

**Confusion matrix — Random Forest (validation):** TN 1,446 · FP 3 · FN 13 · TP 38.

**Selection rule:** highest CV PR-AUC, preferring the simpler model when within
0.005. Random Forest (0.880) is within 0.008 of HistGradientBoosting (0.872) and
is simpler, so it was selected. HistGradientBoosting has better validation
PR-AUC/recall and is the leading candidate for Week 2 after calibration.

### 3.3 Feature importance (Random Forest)

| Rank | Feature | Importance |
|---|---|---|
| 1 | Rotational speed [rpm] | 0.167 |
| 2 | Torque [Nm] | 0.141 |
| 3 | rpm_torque | 0.131 |
| 4 | power_w | 0.131 |
| 5 | temp_diff_k | 0.100 |
| 6 | wear_ratio | 0.087 |
| 7 | wear_torque | 0.086 |
| 8 | Tool wear [min] | 0.079 |

The importance profile matches the AI4I generative rules (power, temperature
difference, wear-torque load), which is expected and should be stated as a
limitation rather than a discovery.

---

## 4. Figures produced

| Figure | File |
|---|---|
| Class balance | `reports/figures/01_class_balance.png` |
| Sensor distributions by failure | `reports/figures/02_sensor_distributions.png` |
| Correlation heatmap | `reports/figures/03_correlation_heatmap.png` |
| Failure mode counts | `reports/figures/04_failure_modes.png` |
| Machine type distribution | `reports/figures/05_machine_types.png` |
| PR curve (validation) | `reports/figures/06_pr_curve_validation.png` |
| Confusion matrix (validation) | `reports/figures/07_confusion_matrix_validation.png` |
| Feature importance | `reports/figures/08_feature_importance.png` |
| Model comparison | `reports/figures/09_model_comparison.png` |
| Calibration curve (validation) | `reports/figures/10_calibration_validation.png` |

---

## 5. Interpretation

- The models perform well because AI4I labels are generated from deterministic
  rules on the same sensors. This is a dataset property, not evidence of field
  performance. The report must say so next to every detection table.
- Accuracy is not reported: with 3.39% positives it would be misleading.
- At the default 0.5 threshold, Random Forest achieves high precision (0.927) but
  recall 0.745, below the 0.80 target. Week 2 will calibrate probabilities and
  choose a validation-based threshold that reaches the recall target without
  collapsing precision.
- The gap between CV and validation for Logistic Regression (0.476 vs 0.356)
  indicates high variance; it is retained only as an interpretable baseline.

---

## 6. Week 2 actions

1. Compare Random Forest and HistGradientBoosting after isotonic/Platt calibration.
2. Select a threshold on validation for `recall ≥ 0.80` at the best precision.
3. Add SHAP top-3 explanations for demo readings.
4. Set up MLflow tracking and log the selected run.
5. Finalise the model card (git SHA, data hash, threshold, limitations).
6. Write the detection Methodology and preliminary Results sections.

---

## 7. Reproduce

```bash
.venv/bin/python scripts/build_all.py
.venv/bin/pytest -q
.venv/bin/ruff check .
```

Artifacts: `reports/metrics.json`, `reports/eda_summary.json`,
`data/processed/split_manifest.json`, `models/model_card.json`.
