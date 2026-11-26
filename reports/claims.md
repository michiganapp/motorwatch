# Claims Register

One row per claim that will appear in the midway or final report. Fill the evidence
column with a file path, metric key or figure number. The `Tier` column is mandatory:

- **1** = real data (AI4I detection)
- **2** = documented simulation (early warning, lead time, false alerts)
- **3** = real run-to-failure data (optional stretch)
- **E** = engineering/measurement (latency, deployment, agent quality)

| # | Claim (draft wording) | Evidence (file / metric / figure) | Tier | Report section | Status |
|---|---|---|---|---|---|
| 1 | The calibrated HGB + isotonic detector achieves PR-AUC 0.9258 on the held-out AI4I test set. | `reports/final_metrics.json:detection.pr_auc` | 1 | Results 7.1 | ☑ |
| 2 | Recall at precision ≥ 0.60 is 0.902 on test; recall at the chosen threshold is 0.784. | `reports/final_metrics.json:detection.recall_at_precision_0.60`, `:detection.recall` | 1 | Results 7.1 | ☑ |
| 3 | Calibration error on test is Brier 0.0055 and log-loss 0.0275. | `reports/final_metrics.json:detection.brier`, `:detection.log_loss` | 1 | Results 7.1 | ☑ |
| 4 | Per-mode test recall is HDF 1.00, OSF 1.00, PWF 0.69, TWF 0.13 and RNF 0.00. | `reports/final_metrics.json:detection.per_failure_mode` | 1 | Results 7.1 | ☑ |
| 5 | The early-warning model detects 81/83 simulated failures within the one-hour window. | `reports/simulation_metrics.json:warning_model.events.detection_rate` | 2 | Results 7.2 (preliminary) | ☑ |
| 6 | Median simulated lead time is 60 min; 93.8% of alerts arrive ≥30 min early. | `reports/simulation_metrics.json:warning_model.events` | 2 | Results 7.2 (preliminary) | ☑ |
| 7 | False alerts are 0.0085 per motor-hour on held-out simulated runs. | `reports/simulation_metrics.json:warning_model.events.false_alerts_per_motor_hour` | 2 | Results 7.2 (preliminary) | ☑ |
| 8 | Single-row scoring p95 is 90 ms on the development machine. | `reports/final_metrics.json:engineering.latency.single_row_p95_ms` | E | Results 7.3 | ☑ |
| 9 | The app cold-starts in X s on Community Cloud. | deployment log / screenshot | E | Results 7.3 | ☐ |
| 10 | Max PSI between AI4I train and test features is 0.0166 — no drift alarm. | `reports/final_metrics.json:drift.max_psi` | E | Results 7.4 | ☑ |
| 11 | The retraining gate blocks the weaker RF candidate (gain −0.044, no approval). | `reports/final_metrics.json:retrain_gate_replay` | E | Results 7.4 | ☑ |
| 12 | 100% of generated explanations are schema-valid and grounded; no LLM was used. | `reports/final_metrics.json:agents` | E | Results 7.5 | ☑ |
| 13 | The reviewer can complete the 8-step demo unaided. | demo checklist | E | Results 7.6 | ☐ |
| 14 | On validation, HGB + isotonic reaches PR-AUC 0.925 and Brier 0.0054. | `reports/metrics.json:calibration.candidates` | 1 | Results 7.1 (preliminary) | ☑ |
| 15 | At threshold 0.658, validation precision is 1.000 and recall 0.863 (target 0.80). | `reports/metrics.json:validation_at_threshold` | 1 | Results 7.1 (preliminary) | ☑ |
| 16 | Isotonic calibration lowers HGB Brier from 0.0070 to 0.0054 and log-loss from 0.0329 to 0.0260. | `reports/metrics.json:calibration.candidates` | 1 | Results 7.1 (preliminary) | ☑ |
| 17 | SHAP attributes the most importance to tool wear, rotational speed and temperature difference. | `reports/metrics.json:shap.global_top`, `reports/figures/11_shap_summary.png` | 1 | Results 7.1 (preliminary) | ☑ |
| 18 | Every build logs params, metrics and artifacts to a local MLflow run. | `reports/metrics.json:mlflow_run_id`, `mlflow.db` | E | MLOps 6.5 | ☑ |
| 19 | All 672 simulated failures satisfy their documented AI4I rule at the failure tick. | `reports/week3_summary.md` §1, `tests/test_simulation.py` | 2 | Results 7.2 (preliminary) | ☑ |
| 20 | The zero-shot instantaneous detector detects 45/83 simulated failures at median 15 min lead. | `reports/simulation_metrics.json:baseline_detector.events` | 2 | Results 7.2 (preliminary) | ☑ |
| 21 | The warning model uses 33 trailing-window features and a validation threshold of 0.923. | `reports/simulation_metrics.json:warning_model` | 2 | Results 7.2 (preliminary) | ☑ |
| 22 | Test recall at the chosen threshold is 0.784, below the 0.80 target set on validation — reported as a miss. | `reports/final_metrics.json:detection.recall` | 1 | Results 7.1 | ☑ |
| 23 | Alert policy deduplicates, escalates, cools down for six ticks and clears after two healthy ticks; all transitions are audited. | `src/alerts/policy.py`, `src/alerts/store.py`, `tests/test_operations.py` | E | MLOps 6.6 | ☑ |

## Rules

1. If a claim cannot be filled with evidence, delete the claim — do not soften it.
2. Never mix tiers in one table without a `Tier` column.
3. Never write "validated early warning" for a Tier 2 result.
4. Update this file in the same commit as the metric or figure.
5. The final report's evidence matrix is generated from this file.
