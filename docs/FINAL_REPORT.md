# Full Report — Structure, Evidence and Submission Pack

**Assumed due:** Mon 4 Jan 2027 (end of Week 6)
**Assumed length:** 25–35 pages excluding references and appendices
**Status:** Template — map to the official course template and rubric.
**Rule:** the report is assembled from `reports/metrics.json`, generated figures and
`reports/claims.md`; no metric is typed by hand.

---

## 1. Page budget

| Chapter | Pages | Words | Key exhibits |
|---|---|---|---|
| Title page + abstract | 1 | 250 | — |
| 1. Introduction | 2.5 | 1,000 | Contributions list |
| 2. Related work | 2.5 | 1,100 | Comparison table |
| 3. Data and governance | 2.5 | 900 | Table 1, Figures 1–3 |
| 4. System architecture | 2.5 | 900 | Figure 4 |
| 5. Methodology | 4.5 | 1,700 | Figures 5–6, Tables 2–3 |
| 6. Implementation and deployment | 3 | 1,000 | Figures 7–9, Table 4 |
| 7. Evaluation and results | 6 | 1,800 | Tables 5–11, Figures 10–16 |
| 8. Discussion | 2.5 | 900 | Evidence matrix |
| 9. Limitations and threats to validity | 1.5 | 600 | Table 12 |
| 10. Ethics, privacy and safety | 1 | 400 | — |
| 11. Conclusion and future work | 1 | 400 | — |
| References | 2 | — | 20–30 refs |
| Appendices | 5–8 | — | Data dictionary, hyperparameters, extra results, model card, demo script, reproducibility |
| **Total** | **~35** | **~10,950** | |

---

## 2. Abstract (250 words)

Include, in order: problem; gap; what was built; data and evidence tiers; headline
detection results with confidence intervals; early-warning results explicitly labelled
simulation; engineering results (latency, deployment); agent/MLOps results; limitations;
conclusion. Do not put a number in the abstract that is not in the results tables.

---

## 3. Chapter guidance

### 3.1 Introduction (2.5 pages)

- Problem and cost of unplanned motor failure.
- Why detection ≠ early warning; why operational path matters.
- Research questions:
  - RQ1: How well can a calibrated model detect failure on AI4I?
  - RQ2: Can a documented simulator support a reproducible early-warning pipeline,
    and what lead time/false-alert trade-off does it show?
  - RQ3: Can the full path (stream → score → policy → alert → audit → retrain) be
    delivered reproducibly on a free reviewer-accessible deployment?
  - RQ4: Can an LLM explanation layer add value without changing decisions or
    fabricating evidence?
- Contributions (4 bullets, each tied to a chapter).
- Scope and non-goals.
- Report structure.

### 3.2 Related work (2.5 pages)

Strands:

1. PdM and condition monitoring; AI4I benchmark; run-to-failure datasets (IMS,
   Paderborn) and what each supports.
2. Imbalanced classification and anomaly detection; PR-AUC; calibration; threshold
   selection under asymmetric costs.
3. MLOps: experiment tracking, model cards, drift detection (PSI/KS), gated retraining.
4. LLM/agentic layers: explanation, tool use, hallucination, human-in-the-loop.

**Table 1 — Positioning:** prior work vs. this project across data, detection, early
warning, MLOps, agents, deployment, evidence honesty. End with the gap statement.

### 3.3 Data and governance (2.5 pages)

- AI4I source, licence, collection context, limitations.
- Table 2 — dataset summary (same as midway Table 1).
- Figures: class balance, distributions by type, correlation heatmap.
- Failure-mode definitions and the deterministic rules.
- The no-time/unique-ID problem and its consequences.
- Split strategy and leakage controls.
- Optional run-to-failure dataset (if used): source, sensors, preprocessing, licence.
- Data governance: no PII, no restricted redistribution, attribution.

### 3.4 System architecture (2.5 pages)

- Figure — offline build vs. online serving.
- Why monolith Streamlit first; optional FastAPI/VPS variant.
- Module contracts and data flow.
- Storage: Parquet replay, SQLite session, ground-truth isolation.
- Security boundaries: auth, secrets, role checks.
- Deployment topology and cost.

### 3.5 Methodology (4.5 pages)

**Detection**

- Features (raw + derived), preprocessing, candidates.
- Class imbalance handling, calibration, threshold selection.
- Evaluation protocol: stratified split, 5-fold CV, single test touch.
- Explainability method.

**Simulator**

- State machine, motor baselines, fault modes and rules.
- Scenarios, timing, determinism, manifests.
- Ground-truth separation and honesty controls.

**Early warning**

- Rolling features, label horizon, candidates, training by run.
- Run-level metrics and alert policy interaction.

**Agents**

- Graph, state schema, prompts, guardrails, fallback.
- Separation of duties: policy decides, agent explains.

**Alert policy**

- Thresholds, transition, cooldown, dedupe, escalation, acknowledgement.
- Delivery and audit.

**Tables:** feature list, hyperparameter search space, alert policy rules.

### 3.6 Implementation and deployment (3 pages)

- Repo structure, build command, CI.
- Streamlit pages and role matrix (Figure: page map).
- Simulation controls and live-update design.
- Auth implementation and demo-account disclaimer.
- Deployment steps, secrets, cold start, sleep behaviour.
- Reproducibility: pinned deps, seeds, hashes, one-command build.
- Cost and operational constraints.

### 3.7 Evaluation and results (6 pages)

Organise by question, not by artifact.

**7.1 Detection (RQ1)** — Table: model comparison (CV mean ± std). Table:
test classification report at selected threshold. Figures: PR curve, ROC curve,
confusion matrix, calibration/reliability curve. Per-mode one-vs-rest table with RNF
caveat. Bootstrap 95% confidence intervals for PR-AUC/recall. Ablation: raw vs derived
features; with/without calibration; threshold sensitivity.

**7.2 Early warning (RQ2)** — Table: run detection rate, median/p10/p90 lead time,
false alerts per motor-hour, missed failures, by scenario and horizon (H = 6/12/24).
Figure: lead-time distribution; example timeline with onset, first alert, failure.
Ablation: window sizes, model families. **Label every table "Simulation (Tier 2)".**

**7.3 Engineering (RQ3)** — Table: scoring latency p50/p95/p99; dashboard render time;
cold start; 30-minute soak test; memory. Deployment evidence: URL, screenshots,
Mac-offline test, CI status.

**7.4 MLOps** — Table: drift PSI/KS before/after drift scenario; retrain candidate vs
production metrics; promotion decision. Figure: drift panel, retrain comparison.
MLflow run IDs and model card excerpt.

**7.5 Agents (RQ4)** — Table: schema validity, fallback rate, latency, sampled grounding
accuracy (n = 30, two raters or explicit rubric), examples of correct and incorrect
outputs. Figure: agent activity screenshot.

**7.6 Usability** — Demo checklist results; optional SUS or think-aloud notes from 2–3
testers; time-to-first-insight.

**Table 10 — Evidence matrix:** every claim, evidence, tier, section. This is the
single most important table in the report.

### 3.8 Discussion (2.5 pages)

- What the detection results mean and do not mean (rule-generated labels).
- Why simulation lead time is a pipeline result, not field validation.
- Trade-off between recall and false alerts; operational implications.
- Where agents help (speed, readability) and where they add risk (over-trust).
- What would change at production scale (data volume, drift, latency, governance).
- Comparison with prior work and the positioning table.

### 3.9 Limitations and threats to validity (1.5 pages)

| Type | Limitation | Mitigation | Residual risk |
|---|---|---|---|
| Construct | AI4I labels are rule-generated | Report PR-AUC, calibration, limitations | High |
| Internal | Simulator and model share distributions | Separate tiers, hidden ground truth, held-out runs | Medium |
| External | No real plant data | Optional IMS/Paderborn; scope statement | High |
| Statistical | Small test set (1,500 rows, ~51 failures) | Confidence intervals, CV | Medium |
| Temporal | No real timestamps | Simulator only; no field claim | High |
| Deployment | Community Cloud sleeps; ephemeral FS | Precompute, resume, CSV export | Medium |
| Security | Demo auth, synthetic data | Disclaimer, hashed passwords, secrets | Low |
| Agent | LLM hallucination | Evidence-only prompts, schema, sampled audit, fallback | Medium |
| Evaluation | Single developer, no user study | Checklist + small tester sample | Medium |

### 3.10 Ethics, privacy and safety (1 page)

- No personal data; synthetic/demo only.
- Data licence and attribution.
- Not safety-critical; no autonomous action; human approval for email/promotion.
- Agent guardrails and transparency.
- Environmental/cost note (free tier; optional ≤ $10 VPS).
- Responsible reporting: no overstated claims; limitations prominent.

### 3.11 Conclusion and future work (1 page)

- Answer RQ1–RQ4 with the headline numbers.
- Contributions restated.
- Future work: real run-to-failure data, edge deployment (Jetson), RUL, CMMS
  integration, real auth/SSO, always-on streaming, multi-site.

---

## 4. Tables to produce

| # | Table | Content |
|---|---|---|
| 1 | Positioning vs. prior work | Data, detection, early warning, MLOps, agents, deployment |
| 2 | Dataset summary | AI4I + optional IMS |
| 3 | Feature list | Raw, derived, rolling |
| 4 | Hyperparameter search | Model, grid, selection metric |
| 5 | Model comparison (CV) | PR-AUC, ROC-AUC, P/R/F1, Brier, mean ± std |
| 6 | Test classification report | Per class + macro |
| 7 | Per-mode one-vs-rest | TWF/HDF/PWF/OSF |
| 8 | Ablation | Raw vs derived; calibration; window size |
| 9 | Early-warning results | Detection rate, lead time, false alerts, by scenario/horizon |
| 10 | Latency/engineering | p50/p95/p99, cold start, soak |
| 11 | Drift + retrain | PSI/KS, before/after metrics, promotion decision |
| 12 | Agent evaluation | Schema, grounding, latency, fallback |
| 13 | Evidence matrix | Claim → evidence → tier → section |
| 14 | Requirements traceability | Requirement → implementation → test → report section |
| 15 | Limitations | Type, limitation, mitigation, residual risk |

## 5. Figures to produce

| # | Figure | Notes |
|---|---|---|
| 1 | Architecture | Offline + online, Mermaid export, 300 dpi |
| 2 | Data overview | Class balance + distributions + correlation (multi-panel) |
| 3 | Simulator timeline | Healthy vs degrading, onset/failure markers |
| 4 | Detection PR curve | Test set, selected threshold marked |
| 5 | Confusion matrix | Test set |
| 6 | Calibration curve | Reliability diagram + Brier |
| 7 | Feature importance | Global + one local SHAP example |
| 8 | Early-warning lead-time distribution | Histogram/box by scenario |
| 9 | Alert timeline example | Warning → critical → failure, lead time |
| 10 | Dashboard overview | 10 motors + banner |
| 11 | Motor analytics | Trends + timeline |
| 12 | Sensor logs + audit | Chart + table + CSV |
| 13 | MLOps panel | Drift + retrain comparison |
| 14 | Agent activity | Evidence + recommendation + draft + fallback badge |
| 15 | Latency benchmark | p50/p95/p99 |
| 16 | Gantt / actual timeline | Planned vs actual |

All captions must state the evidence tier and sample size.

---

## 6. Statistical reporting

- Report **95% bootstrap confidence intervals** (1,000 resamples) for PR-AUC, recall,
  precision and F1 on the test set.
- Report mean ± std across 5 CV folds.
- For lead time, report median, IQR, p10/p90, n.
- For false alerts, report count and rate per motor-hour with denominator.
- For latency, report p50/p95/p99 and n.
- Do not report accuracy as a headline metric.
- Do not compare numbers across tiers in one table without a tier column.

---

## 7. Reproducibility appendix

Include:

- `git` tag/commit used for the final results.
- Python version and pinned `requirements.txt` hash.
- Data SHA-256 and source URL.
- Commands: `python scripts/build_all.py`, `streamlit run app.py`, `pytest -q`.
- MLflow run IDs for detection and early warning.
- Model card JSON.
- Random seeds and simulator config hash.
- Hardware used for latency numbers.
- Deployed URL and date tested.

---

## 8. Viva / demo preparation

**Likely questions and where the answer lives:**

| Question | Answer location |
|---|---|
| Why not claim real early warning? | §3.3, §7.2, §9 |
| Why is AI4I easy? | §3.3 (rule-generated labels), §8 |
| How did you avoid leakage? | §5, tests, §9 |
| Why PR-AUC, not accuracy? | §5, §3.2 |
| How is the threshold chosen? | §5 (validation, recall target) |
| What happens if the LLM is down? | §5, §7.5 (fallback) |
| Can an agent send an alert? | §5 (policy only), §10 |
| What breaks at scale? | §8, §9 |
| What would you do with real data? | §11 |
| Is this deployed and reproducible? | §6, appendix |

**Demo backup plan:** deployed URL → local `streamlit run app.py` → recorded video →
screenshots. Never debug live.

---

## 9. Submission checklist

- [ ] Official template and rubric followed
- [ ] Page/word limit respected
- [ ] Abstract ≤ 250 words
- [ ] All figures 300 dpi, numbered, captioned, referenced
- [ ] All tables numbered and referenced
- [ ] Confidence intervals reported
- [ ] Every claim has an evidence tier
- [ ] Evidence matrix complete
- [ ] Requirements traceability complete
- [ ] Limitations section substantive (not one paragraph)
- [ ] Ethics/safety section included
- [ ] References 20–30, consistent style, all cited
- [ ] Code/repo link + tag; deployed URL
- [ ] Model card and data dictionary in appendix
- [ ] Reproducibility commands tested on a fresh clone
- [ ] Plagiarism check passed
- [ ] PDF naming convention, backup copy, submission confirmation saved
- [ ] Demo rehearsed twice; backup video recorded

---

## 10. Marking-rubric mapping (generic)

| Typical criterion | Where addressed |
|---|---|
| Problem definition and objectives | Ch. 1 |
| Literature review | Ch. 2 |
| Data understanding and preparation | Ch. 3, Ch. 5 |
| Methodology and technical depth | Ch. 4–5 |
| Implementation quality | Ch. 6, appendix |
| Results and evaluation | Ch. 7 |
| Critical discussion and limitations | Ch. 8–9 |
| Ethics and responsible AI | Ch. 10 |
| Communication and structure | Whole document |
| Demo and viva | §8 |
| Reproducibility | Appendix |

If the official rubric weights a criterion differently, adjust the page budget, not the
honesty of the claims.
