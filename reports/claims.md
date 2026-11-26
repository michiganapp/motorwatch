# Claims Register

One row per claim that will appear in the midway or final report. Fill the evidence
column with a file path, metric key or figure number. The `Tier` column is mandatory:

- **1** = real data (AI4I detection)
- **2** = documented simulation (early warning, lead time, false alerts)
- **3** = real run-to-failure data (optional stretch)
- **E** = engineering/measurement (latency, deployment, agent quality)

| # | Claim (draft wording) | Evidence (file / metric / figure) | Tier | Report section | Status |
|---|---|---|---|---|---|
| 1 | The detection model achieves PR-AUC X on the held-out AI4I test set. | `reports/metrics.json:detection.test.pr_auc` | 1 | Results 7.1 | ☐ |
| 2 | The detection model reaches recall X at precision ≥ 0.60. | `reports/metrics.json:detection.test.recall_at_p60` | 1 | Results 7.1 | ☐ |
| 3 | Calibration error (Brier) is X. | `reports/metrics.json:detection.test.brier` | 1 | Results 7.1 | ☐ |
| 4 | Per-mode recall is X for TWF/HDF/PWF/OSF. | `reports/metrics.json:detection.per_mode` | 1 | Results 7.1 | ☐ |
| 5 | The simulator alerts on X% of fault runs before failure. | `reports/metrics.json:early_warning.run_detection_rate` | 2 | Results 7.2 | ☐ |
| 6 | Median simulation lead time is X minutes. | `reports/metrics.json:early_warning.lead_time.median` | 2 | Results 7.2 | ☐ |
| 7 | False alerts are ≤ X per motor-hour on healthy runs. | `reports/metrics.json:early_warning.false_alerts_per_motor_hour` | 2 | Results 7.2 | ☐ |
| 8 | Scoring latency p95 is X ms. | `reports/metrics.json:engineering.latency.p95` | E | Results 7.3 | ☐ |
| 9 | The app cold-starts in X s on Community Cloud. | deployment log / screenshot | E | Results 7.3 | ☐ |
| 10 | The drift scenario produces PSI > 0.20 on at least one feature. | `reports/metrics.json:drift.psi` | E | Results 7.4 | ☐ |
| 11 | The retrained candidate improves PR-AUC by X and is gated by admin approval. | `reports/metrics.json:retrain.comparison` | E | Results 7.4 | ☐ |
| 12 | 100% of agent outputs are schema-valid; sampled grounding is X%. | `reports/metrics.json:agents` | E | Results 7.5 | ☐ |
| 13 | The reviewer can complete the 8-step demo unaided. | demo checklist | E | Results 7.6 | ☐ |
| 14 | On validation, HGB + isotonic reaches PR-AUC 0.925 and Brier 0.0054. | `reports/metrics.json:calibration.candidates` | 1 | Results 7.1 (preliminary) | ☑ |
| 15 | At threshold 0.658, validation precision is 1.000 and recall 0.863 (target 0.80). | `reports/metrics.json:validation_at_threshold` | 1 | Results 7.1 (preliminary) | ☑ |
| 16 | Isotonic calibration lowers HGB Brier from 0.0070 to 0.0054 and log-loss from 0.0329 to 0.0260. | `reports/metrics.json:calibration.candidates` | 1 | Results 7.1 (preliminary) | ☑ |
| 17 | SHAP attributes the most importance to tool wear, rotational speed and temperature difference. | `reports/metrics.json:shap.global_top`, `reports/figures/11_shap_summary.png` | 1 | Results 7.1 (preliminary) | ☑ |
| 18 | Every build logs params, metrics and artifacts to a local MLflow run. | `reports/metrics.json:mlflow_run_id`, `mlflow.db` | E | MLOps 6.5 | ☑ |

## Rules

1. If a claim cannot be filled with evidence, delete the claim — do not soften it.
2. Never mix tiers in one table without a `Tier` column.
3. Never write "validated early warning" for a Tier 2 result.
4. Update this file in the same commit as the metric or figure.
5. The final report's evidence matrix is generated from this file.
