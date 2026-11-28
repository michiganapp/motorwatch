# MotorWatch — Full Report (working draft)

**Subtitle:** A reproducible predictive-maintenance pipeline with detection,
simulated early warning and MLOps
**Status:** draft after final evaluation · **Assumed submission:** Mon 4 Jan 2027
**Evidence rule:** every number is traceable to `reports/final_metrics.json`,
`reports/metrics.json`, `reports/simulation_metrics.json` or a committed figure.

> Before submission: fill the title-page fields marked `[TO FILL]`, map headings to
> the official course template, confirm the date, and attach screenshots of the
> deployed app. **No field validation was performed.** Tier 2 results are from a
> documented simulator and are never described as validated early warning.
>
> **28 Nov 2026 — dataset switch (work in progress).** The official capstone data
> is `engine_data.csv` (six engine sensors, binary `Engine Condition`), and the
> interim has been rebuilt on it. The AI4I numbers in this draft are from the
> earlier prototype and must be recomputed for the engine dataset before this
> report is submitted. The model is a tuned Gradient Boosting classifier
> (validation ROC-AUC 0.6982, PR-AUC 0.7953); the engine test split remains
> frozen. See `docs/SUBMISSION_PLAN.md`.

---

## Title page (fill before submission)

- **Author / programme / cohort / mentor:** [TO FILL]
- **Date:** [TO FILL — confirm; assumed 4 Jan 2027]
- **Repository:** https://github.com/michiganapp/motorwatch
- **Deployed app:** https://motorwatch-4nfu79jnnwa3jtzdn8uv3h.streamlit.app
- **Word count and declaration:** [TO FILL]

---

## Abstract

Unplanned motor failure causes downtime and costly diagnosis, but most
predictive-maintenance coursework stops at an offline classifier. MotorWatch is a
reviewer-facing proof of concept that covers detection, a measured early-warning
protocol, an operations console and the supporting MLOps trail. Detection uses
the public AI4I 2020 dataset (10,000 readings, 3.39% failures, five failure
modes). Because AI4I has no timestamps or repeat runs, early warning is
evaluated on a deterministic ten-motor simulator whose fault rules follow the
dataset's generative conditions; these results are labelled Tier 2.

On the frozen AI4I test split, the calibrated histogram gradient boosting model
reaches PR-AUC **0.9258**, ROC-AUC **0.9800**, precision **1.000**, recall
**0.784**, F1 **0.879** and Brier **0.0055** at a validation-chosen threshold of
0.658. Recall at a precision floor of 0.60 is **0.902**. On held-out simulated
runs, the early-warning model detects **81/83** failures inside a one-hour
window with a median in-window lead of **60 minutes** and **0.0085** false alerts
per motor-hour; the zero-shot instantaneous detector detects 45/83 at 15 minutes.
Single-row scoring p95 is **90 ms**, drift across AI4I train/test features stays
below **0.017 PSI**, and all generated agent explanations are schema-valid and
grounded. The main limitation is that both tasks inherit rules from their
generator; no plant validation was performed. The report separates real-data and
simulation evidence in every result table and documents the deployment and
retraining gates still to be exercised publicly.

---

## 1. Introduction

The business problem is unplanned failure on a ten-motor assembly line. Detection
("is this reading a failure?") and early warning ("will this motor fail within
the next hour?") are different questions requiring different data and different
evidence. AI4I 2020 can support the first but not the second: it has no
timestamps and all 10,000 Product IDs are unique.

**Objectives.** O1: calibrated detection with an explicit operating point.
O2: a documented simulator and measured lead-time protocol. O3: an operations
console connecting models, alerts, audit and MLOps. O4: honest, tiered claims.

**Contributions.** (a) A tiered evidence design that keeps synthetic results out
of real-data claims; (b) a reproducible simulator with rule-defined failures and
ground truth separated from model inputs; (c) a single-command build, a
final-evaluation script that alone may read the test split, and a dashboard that
reads those artefacts directly.

**Scope.** Ten virtual motors, tabular sensors, Python/Streamlit, local MLflow,
evidence-only explanations. Out of scope: real hardware, safety certification,
RUL claims on AI4I and any claim of field-validated early warning.

---

## 2. Related work

The work draws on four strands: condition monitoring and the AI4I benchmark;
imbalanced classification with PR-AUC, calibration and tree ensembles;
MLOps practice (experiment tracking, model cards, drift and gated retraining);
and LLM-based explanation layers with hallucination risk and deterministic
policy first. Specific references are listed at the end; the gap addressed is
that few student projects show the complete alert → audit → retraining path with
an explicit evidence tier on every result.

---

## 3. Data and governance

| Property | Value |
|---|---|
| Source | AI4I 2020, UCI, CC BY 4.0 (Matzka, 2020) |
| Rows / columns / missing | 10,000 / 14 / 0 |
| Failures | 339 (3.39%), ratio 1:28 |
| Modes | TWF 46 · HDF 115 · PWF 95 · OSF 98 · RNF 19 |
| Types | L 6,000 · M 2,997 · H 1,003 |
| Split | 7,000 / 1,500 / 1,500 (237 / 51 / 51 failures), seed 42 |

Three properties constrain the design: no timestamp, unique product IDs (so no
group split), and rule-generated labels on the same sensors. Data provenance,
SHA-256 hashes, licences and limitations are recorded in `models/model_card.json`.

The split manifest hashes UDIs per split; `scripts/evaluate_final.py` re-checks
the test hash before evaluating and refuses to run on a mismatch. Calibration,
threshold and critical band were selected on validation; the test split was read
only once, at final evaluation.

---

## 4. System architecture

**Offline:** `scripts/build_all.py` runs data validation → split → EDA →
detection calibration/SHAP/MLflow → simulator → early-warning evaluation.
`scripts/evaluate_final.py` is a separate entry point for the frozen test split.

**Online:** `app.py` is a Streamlit operations console with ten motor tiles,
sensor charts, alerts with acknowledgement, an agent panel, audit trail and
admin surface. Live tiles and agent text are explicitly mocked; model metrics,
model cards and figures are read from the build artefacts.

**Data stores:** CSV/Parquet for data, `mlflow.db` (SQLite) for experiment
tracking, `data/local/alerts.db` for alert state and audit (git-ignored).
Community Cloud is the intended host; local-only at this stage.

---

## 5. Methodology

**Detection.** Thirteen features (five sensors, five engineered quantities,
three type dummies). Six candidates: RF and HGB, each uncalibrated, sigmoid and
isotonic, with 5-fold training CV as context. Selection on validation: highest
PR-AUC, then lower Brier, then simpler model → HGB + isotonic. Threshold 0.658
is the lowest threshold meeting recall ≥ 0.80 at best validation precision;
critical band 0.992 is a high-precision escalation band.

**Simulator.** Ten motors, five-minute steps, 2,000 ticks per run; 16 runs split
12/2/2. Degradation episodes in TWF/HDF/PWF/OSF ramp sensors; failure occurs at
the first crossing of the documented AI4I rule. Nuisance spikes are sensor-only
and never failures. Ground truth lives in a separate event table. Runs are
seeded from `(seed, split, index)` and tests assert reproducibility.

**Early warning.** Thirty-three features (instantaneous plus rolling mean/std
and 12-tick deltas). Label: failure within 12 ticks (60 minutes). First 12 ticks
are warm-up. Threshold 0.923 chosen on validation for recall ≥ 0.80. A detection
must fall in the final hour before failure; alerts outside all such windows are
false alarms. Median lead is capped by this window.

**Alert policy.** Deterministic state machine: warning opens on threshold cross,
critical escalates immediately, duplicates are suppressed while open, re-open is
blocked for a six-tick cooldown, and the alert clears after two healthy ticks.
Acknowledgement suppresses re-notification but not escalation.

**Drift and retraining.** PSI with ten quantile bins; thresholds 0.10 warning and
0.20 alert. A candidate may be promoted only if validation PR-AUC improves by
≥ 0.01, Brier does not worsen, and a manager/admin approves. No automatic
deployment exists.

**Explanations.** A template layer formats existing metrics with evidence keys
and tier labels. An LLM hook is disabled unless `MW_LLM_PERMISSION=1`; the
evaluated run used no LLM. Schema validation and grounding checks are enforced.

---

## 6. Implementation and deployment

The build is one command; tests and lint run in CI (`.github/workflows/ci.yml`).
Artefacts include calibrated and early-warning models, two model cards, metrics
JSON files, 16 figures and MLflow runs. **Deployment target (rubric): Streamlit
Community Cloud** with `requirements.txt` pinned; secrets stay in ignored
`.streamlit/secrets.toml`. **GitHub Codespaces is not a deployment target**: its
forwarded URL is temporary and access-controlled, so it cannot satisfy the
"Streamlit Community Cloud link + screenshot" criterion. It is used only for
development and the viva (`docs/CODESPACES.md`). Hugging Face is not used.

The final app must load `models/engine_best.joblib` by a repository-relative path
and expose a Predict page with six numeric sensor inputs saved into a
`pandas.DataFrame` before scoring. The end-to-end workflow will live in
`pipeline.yml` and must commit updated artefacts back to `main`
(`permissions: contents: write`, `[skip ci]` on the commit) to satisfy the
automation criterion.

**Current state: not deployed** — the URL is a submission placeholder and
cold-start timing is therefore not measured. Always-on/VPS hosting remains an
open decision. The repository owner is also unresolved: prior course repos use
`michiganapp`, while the authenticated GitHub CLI account is `oneteamus` with
read-only access to them.

---

## 7. Evaluation and results

### 7.1 Detection — Tier 1, frozen AI4I test set

**Table 1 — Test results at the validation-chosen threshold**

| Metric | Value |
|---|---|
| Threshold / critical band | 0.658 / 0.992 |
| PR-AUC / ROC-AUC | **0.9258 / 0.9800** |
| Precision / recall / F1 | **1.000 / 0.784 / 0.879** |
| Brier / log-loss | 0.0055 / 0.0275 |
| Recall at precision ≥ 0.60 | **0.902** |
| Confusion matrix | TN 1,449 · FP 0 · FN 11 · TP 40 |

The PR-AUC target (≥ 0.80) and the recall-at-precision-0.60 target (≥ 0.80) are
met. The chosen threshold's recall of 0.784 is **below** the 0.80 target set on
validation: validation had 51 positives and the estimate moved by about two
percentage points on the 51 test positives. This is reported as a miss, not
smoothed over; the cost-sensitive operating point (recall 0.902 at precision
≥ 0.60) is the actionable alternative.

**Table 2 — Per-mode recall on test**

| Mode | Support | TP | Recall | Precision |
|---|---|---|---|---|
| TWF | 8 | 1 | 0.125 | 1.000 |
| HDF | 18 | 18 | 1.000 | 1.000 |
| PWF | 13 | 9 | 0.692 | 1.000 |
| OSF | 15 | 15 | 1.000 | 1.000 |
| RNF | 2 | 0 | 0.000 | — |

Tool-wear failures are the weak mode at this threshold: only one of eight is
caught. RNF is random-noise failure by definition and should not be expected to
be predictable. Multi-label co-occurrence means mode supports overlap.

### 7.2 Early warning — Tier 2, held-out simulated runs

**Table 3 — 83 simulated failures**

| Metric | Early warning | Instantaneous detector |
|---|---|---|
| Detected in the one-hour window | **81 (97.6%)** | 45 (54.2%) |
| Median in-window lead | 60 min | 15 min |
| Share with ≥ 30 min lead | 93.8% | 42.2% |
| False alerts per motor-hour | 0.0085 | 0.0165 |
| Row-level PR-AUC | 0.921 | 0.254 |

The model was trained on the generator's train runs; the detector baseline was
applied zero-shot. Lead time is capped at one hour by construction. These are
Tier 2 results about a measurement protocol, not field performance.

### 7.3 Engineering, drift, gating and agents

| Check | Result | Target | Status |
|---|---|---|---|
| Single-row scoring p95 | 90.1 ms | ≤ 150 ms | Met |
| Batch-1,500 scoring p95 | 90.6 ms | informational | — |
| Max PSI, AI4I train vs test | 0.0166 | < 0.10 | Stable |
| PSI, AI4I validation vs simulated scores | 0.1832 | warning band | Expected (Tier 2) |
| Retrain gate replay (RF vs selected HGB) | hold | gain ≥ 0.01 + approval | Correctly blocked |
| Agent schema-valid / grounded | 100% / 100% | 100% / ≥ 90% | Met |
| Cold start on public host | not measured | ≤ 60 s | Pending deployment |
| Reviewer demo completion | not yet run | unaided | Pending |

The gate replay correctly refuses the weaker RF candidate: PR-AUC gain −0.044,
Brier worsens by 0.0043, and no approval was given.

---

## 8. Discussion

The detector ranks failures well on the real-data test split while producing no
false positives at the chosen threshold. The trade-off is recall: seven test
failures were already missed in validation-like conditions, and eleven were
missed on test, concentrated in tool-wear failures. A lower threshold recovers
recall (0.902 at precision ≥ 0.60) and is the better operating point if missed
failures cost more than false alarms.

The early-warning result is larger in magnitude but weaker in evidential status.
The simulator encodes the same rules the detector learns, so a trend model can
learn ramps that precede them. Its value is the protocol: known onset, held-out
runs, an explicit warning horizon and false-alert accounting. The instantaneous
detector's poor showing is partly a zero-shot artefact.

Engineering checks are within target on the development machine. Drift within
AI4I is negligible; drift against simulated scores lands in the warning band as
expected and is not treated as a production alarm.

---

## 9. Limitations and threats to validity

1. AI4I labels are rule-generated from the same sensors; high scores are expected.
2. Test split has only 51 positives; recall estimates are noisy (one reading ≈ 2 pp).
3. Tool-wear failures are poorly detected at the chosen threshold (1/8 test).
4. The simulator is authored and interpreted by the same person; Tier 2 results
   validate a protocol, not a plant.
5. Lead time is capped by the one-hour horizon; it is not an RUL estimate.
6. Warning scores are ranking scores, not calibrated probabilities.
7. No public deployment or cold-start measurement yet; demo auth is local.
8. Explanations are templates; the LLM path is permission-gated and unexercised.

---

## 10. Ethics, privacy and safety

The system is a teaching prototype and is **not** for safety-critical or
autonomous use. No personal data is used; AI4I is public and CC BY 4.0. Simulated
alerts must remain visibly labelled. An LLM, if ever enabled, may reword
evidence but must not add facts; all actions remain behind a deterministic policy
and human acknowledgement. Alert thresholds are demo policy values, not
engineering limits.

---

## 11. Conclusion and future work

MotorWatch now provides a reproducible build, a calibrated Tier 1 detector with
honest test results, a Tier 2 early-warning protocol with lead-time and false
alert measurement, an alert/audit layer, drift and retraining gates, and an
evidence-only explanation layer. The next steps are public deployment, a full
reviewer demo, a threshold review that favours recall for tool-wear failures,
and — only with access to genuine run-to-failure data (NASA IMS/Paderborn) — a
Tier 3 evaluation of real predictive lead time.

---

## Reproducibility appendix

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/build_all.py          # Tier 1 + Tier 2 artefacts
.venv/bin/python scripts/evaluate_final.py     # the only script that opens the test split
.venv/bin/pytest -q                            # 48 tests
.venv/bin/ruff check .
.venv/bin/streamlit run app.py
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Key artefacts: `reports/final_metrics.json`, `reports/simulation_metrics.json`,
`reports/metrics.json`, `models/model_card.json`, `models/early_warning_card.json`,
`reports/figures/*.png`, `mlflow.db`.

## Viva / demo checklist (8 steps)

1. Start the app; show the simulated banner and the ten-motor overview.
2. Open motor M-03 via `?motor=M-03`; show trends, gauge and timeline.
3. Inject a fault; show the alert appearing in the log.
4. Acknowledge the alert as engineer; show the audit row written to SQLite.
5. Open "Alerts & MLOps"; show the calibrated detector metrics and SHAP figure.
6. Show the Tier 2 early-warning cards, health trace and lead-time figure.
7. Show the final test metrics, including the recall miss and per-mode table.
8. Show `mlflow ui`, both model cards and the claim→evidence register.

## Submission checklist

- [ ] Official template and rubric mapped; headings renamed if required.
- [ ] Title page, date, repo and deployed URL filled.
- [ ] Screenshots captured from the deployed app.
- [ ] Word count and original-work declaration added.
- [ ] Open decisions in `06_DECISION_LOG.md` closed (dates, hosting, LLM, email).

---

## References

1. Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI ML Repository. https://doi.org/10.24432/C5HS5C
2. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
3. Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
4. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
5. Zadrozny, B. & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *KDD*.
6. Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
7. Mitchell, M. et al. (2019). Model cards for model reporting. *FAT\**.
8. Sculley, D. et al. (2015). Hidden technical debt in machine learning systems. *NeurIPS*.
9. Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR*, 12, 2825–2830.
10. MLflow (2026). *Documentation*. https://mlflow.org/docs/latest/
11. Streamlit (2026). *Documentation*. https://docs.streamlit.io/
12. Saxena, A., Goebel, K., Simon, D. & Saha, Z. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *IEEE PHM*.

> Verify citation details against the course style before submission.
