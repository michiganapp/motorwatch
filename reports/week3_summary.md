# Week 3 Summary — Ten-Motor Simulator and Early Warning

**Build date:** 26 Nov 2026
**Command:** `.venv/bin/python scripts/build_all.py`
**Status:** Week 3 complete · AI4I test set untouched
**Evidence tier:** Tier 2 (documented simulation; early warning and lead time)
**Artifacts:** `reports/simulation_metrics.json`, `models/early_warning.joblib`,
`models/early_warning_card.json`, `data/processed/simulated_*.parquet`

---

## 1. Why a simulator was needed

AI4I 2020 has **no timestamps and no repeat runs**; every Product ID is unique.
It is therefore impossible to measure whether an alert arrived *before* a
failure, or how many minutes of warning were available. Any such claim on AI4I
alone would be false.

Week 3 adds a **documented ten-motor scenario generator** (not a digital twin)
that produces a sensor stream with:

- five-minute steps over 2,000 ticks per run (~7 simulated days),
- 10 motors of types L/M/H with stable baselines,
- four degradation modes (TWF, HDF, PWF, OSF) — RNF is excluded because it is
  random by definition,
- a known degradation **onset**, and a **failure** at the moment the sensor
  stream first crosses the corresponding AI4I rule,
- short nuisance sensor spikes that are *not* labelled failures.

The failure rules are the documented AI4I conditions: tool wear ≥ 200 min;
temperature difference < 8.6 K **and** speed < 1,380 rpm; power outside
3,500–9,000 W; wear × torque above the type-specific 11–13k min·Nm limit.
All 672 recorded failures satisfy their rule at the recorded tick.

**This is Tier 2 evidence.** It demonstrates a measurement protocol for lead
time; it does not demonstrate field performance.

---

## 2. Campaign configuration

| Property | Value |
|---|---|
| Motors | 10 (types L/M/H) |
| Runs | 16: 12 train / 2 validation / 2 test |
| Ticks per run | 2,000 at 5 min (9.7 simulated days) |
| Rows | 320,000 |
| Failures | 672 (OSF 177, TWF 172, HDF 164, PWF 159) |
| Degradation lead | 5–1,680 min, median 640 min (10.7 h) |
| Motor-hours (test) | 3,333 |
| Seed | 42 |

Runs — not rows — are split, so overlapping windows cannot leak between
training and evaluation. The same seed reproduces the entire campaign exactly
(covered by tests).

---

## 3. Early-warning model

**Task:** will this motor fail within the next **12 ticks = 60 simulated
minutes**?

**Features (33):** the 13 instantaneous AI4I features plus, per sensor, rolling
mean over 6 and 12 ticks, rolling standard deviation over 12 ticks and the
12-tick delta. The first 12 ticks of each run are warm-up and are dropped.

**Model:** class-balanced HistGradientBoosting (250 iterations). The threshold
is chosen on validation at **0.923** for recall ≥ 0.80 with the best precision.

| Split | Rows | Positives | PR-AUC | Precision | Recall |
|---|---|---|---|---|---|
| Validation | 39,760 | 1,079 | 0.916 | 0.856 | 0.803 |
| Test (held-out runs) | 39,760 | 1,079 | **0.921** | 0.854 | 0.845 |

Test ROC-AUC 0.997, F1 0.850; confusion matrix TN 38,525 · FP 156 · FN 167 ·
TP 912.

These numbers describe a much harder task than Tier 1 detection (1-hour
forecast rather than identifying a current failure), so they must not be
compared directly with the 0.925 detection PR-AUC.

---

## 4. Lead-time evaluation (83 test failures)

A detection counts only if an alert falls **inside the final hour** before the
failure — the model's promised horizon. Alerts outside every such window are
false alarms, even when a failure occurs later.

| Metric | Early-warning model | Instantaneous detector (Week 2) |
|---|---|---|
| Failures detected in window | **81 / 83 (97.6%)** | 45 / 83 (54.2%) |
| Median lead time | **60 min** | 15 min |
| Mean lead time | 53.8 min | 25.7 min |
| Share with ≥ 30 min lead | **93.8%** | 42.2% |
| False-alert episodes | 28 / 129 | 55 / 111 |
| False alerts per motor-hour | **0.0085** | 0.0165 |
| Row-level PR-AUC | 0.921 | 0.254 |

Interpretation:

- The trend model delivers a genuine one-hour warning on almost every
  simulated failure, with roughly one false alarm per 118 motor-hours.
- The instantaneous detector is applied **zero-shot**: it was trained on AI4I,
  never on this simulator. It reacts mainly when sensor values already look
  like a failure, so its lead time is short and its recall of in-window
  failures is low.
- The median of 60 min is a **ceiling effect**: the evaluation window is one
  hour, so an alert raised at or before the window start is credited with 60
  minutes. Use the "share with ≥ 30 min" and "false alerts per motor-hour"
  columns for a less compressed comparison.

---

## 5. Figures

| Figure | File |
|---|---|
| Health, score and alert around one failure | `reports/figures/14_simulation_health_trace.png` |
| Lead-time comparison | `reports/figures/15_lead_time_comparison.png` |
| Warning-model PR curve | `reports/figures/16_warning_pr_curve.png` |

All three are also shown in the dashboard's "Alerts & MLOps" tab under
"Early warning · simulated campaigns", with the live JSON metrics in an
expander.

---

## 6. Limitations

1. **The generator defines the answers.** The model learns the simulator's
   ramps and rule thresholds. Good scores show the evaluation protocol works,
   not that a plant would behave this way.
2. **Rule-matched failures are easier than field failures.** The sensors that
   cause the label are the sensors the model sees.
3. **Lead time is capped by the horizon.** A 60-minute median does not mean 60
   minutes of warning in the physical world.
4. **No calibration of the warning scores.** The threshold is chosen for
   recall; the probabilities are ranking scores only.
5. **Unfair baseline in one direction, fair in another.** The detector is
   zero-shot against simulated data (disadvantage), but the warning model is
   trained on the same generator (advantage). The comparison shows what each
   model was designed to do, not a head-to-head field trial.
6. **The AI4I test set has still not been used.** It remains frozen for the
   final evaluation.

---

## 7. Reproduce

```bash
.venv/bin/python scripts/build_all.py          # includes the simulator stage
.venv/bin/python scripts/build_all.py --skip-sim  # Tier 1 only, faster
.venv/bin/pytest -q
.venv/bin/ruff check .
```

Simulated readings and events are written to `data/processed/` (git-ignored).
`models/early_warning_card.json` records the simulator configuration, target,
threshold, metrics and limitations.

---

## 8. Next: midway report

The midway report can now use:

- **Tier 1:** AI4I detection — calibration, threshold, SHAP (Week 2).
- **Tier 2:** simulator — early-warning coverage, lead time, false alerts (this
  document).
- **Evidence-tier labels** on every result, with the limitations above quoted
  verbatim.
- **Open decisions** from `06_DECISION_LOG.md`: report dates, hosting, LLM
  permission and email requirement.
