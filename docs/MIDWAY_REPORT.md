# Midway Report — Structure, Content and Submission Pack

**Assumed due:** Mon 14 Dec 2026 (end of Week 3)
**Assumed length:** 10–15 pages excluding references and appendices
**Status:** Template — replace placeholders, then map to the official course template.
**Rule:** every number in this report must come from `reports/metrics.json` or a
committed figure. Do not hand-type metrics.

> If the course provides a mandatory template or rubric, that overrides this outline.
> Keep the section order but rename headings to match the rubric.

---

## 1. Page budget

| Section | Pages | Words (approx.) | Figures/tables |
|---|---|---|---|
| Title page + abstract | 1 | 200 | — |
| 1. Introduction and objectives | 1.5 | 600 | — |
| 2. Related work | 1.5 | 700 | — |
| 3. Data | 2 | 800 | Table 1, Figures 1–3 |
| 4. Methodology and architecture | 3 | 1,200 | Figure 4 (architecture), Figure 5 (simulator) |
| 5. Preliminary results | 2.5 | 700 | Table 2, Table 3, Figures 6–8 |
| 6. Prototype | 1.5 | 500 | Figures 9–11 (screenshots) |
| 7. Evaluation plan | 1 | 450 | Table 4 |
| 8. Risks and mitigations | 0.5 | 250 | Table 5 |
| 9. Timeline and next steps | 0.5 | 250 | Figure 12 (Gantt) |
| References | 1 | — | 8–12 refs |
| Appendix | 1–2 | — | repo link, data dictionary |
| **Total** | **~15** | **~5,650** | |

---

## 2. Title page

**Title:** MotorWatch — A Reproducible Predictive-Maintenance Pipeline with
Detection, Simulated Early Warning, and MLOps

**Subtitle:** Midway report

Include: name, programme, cohort, mentor, date, repo URL, deployed URL (if live),
word count, declaration of original work.

---

## 3. Abstract (200 words)

Draft skeleton:

> Unplanned motor failures disrupt assembly lines and are costly to diagnose.
> This capstone builds MotorWatch, a reviewer-facing predictive-maintenance proof of
> concept that detects motor failure from sensor readings, demonstrates early warning
> on a reproducible ten-motor replay, and exposes the full operational path from
> streaming data to alerts, audit and controlled retraining. Detection is trained and
> evaluated on the public AI4I 2020 dataset (10,000 readings, 3.39% failures, five
> failure modes). Because AI4I contains no time dimension, early warning is evaluated
> separately on a documented simulator whose fault rules follow the dataset's
> generative conditions; results from this tier are explicitly labelled as simulation,
> not field-validated prediction. At the midway point, the detection baseline achieves
> [PR-AUC], [recall] and [F1] on a held-out test set, and the simulator produces
> deterministic ten-motor runs with ground-truth onset and failure timestamps kept
> outside the model. The remaining work is the Streamlit dashboard, alert policy,
> LangGraph explanation layer, drift monitoring and deployment. The report states the
> evidence tier for every claim and defines measurable success criteria for the final
> submission.

---

## 4. Section-by-section content

### 4.1 Introduction and objectives (1.5 pages)

Include:

- Business problem: unplanned motor failure, maintenance cost, downtime.
- Why detection and early warning are different questions.
- Why an operational path (alerts, audit, MLOps) matters, not just a notebook.
- Objectives O1–O4 mapped to the goals in SPEC §2.1.
- Scope: ten virtual motors, AI4I, Streamlit, simulated replay; out of scope: real
  hardware, safety certification, RUL claims on AI4I.
- Contributions (3 bullets): tiered evidence design; reproducible simulator with
  hidden ground truth; operational dashboard + MLOps path.

**Do not** claim field-validated early warning anywhere in this section.

### 4.2 Related work (1.5 pages)

Cover 4 strands, 8–12 references:

1. Predictive maintenance and condition monitoring (AI4I paper; review articles).
2. Imbalanced failure classification and anomaly detection (RF, gradient boosting,
   Isolation Forest; PR-AUC vs accuracy).
3. MLOps and model lifecycle (MLflow; model cards; drift/PSI; retraining).
4. LLM/agentic explanation layers and their risks (hallucination, human-in-the-loop).

End with a gap statement: most student work reports a classifier only; few show the
streaming, alerting, audit and retraining path with explicit evidence tiers. This
project addresses that gap at proof-of-concept scale.

### 4.3 Data (2 pages)

Include:

- Source and licence (AI4I 2020, UCI, CC BY 4.0).
- **Table 1 — Dataset summary:** rows, columns, types, failure rate, mode counts,
  ranges, missing values.
- **Figure 1 — Class balance** (339 vs 9,661).
- **Figure 2 — Sensor distributions by type** (small multiples).
- **Figure 3 — Correlation heatmap** of sensors + failure.
- The three consequences from SPEC §6.1: no time, unique Product IDs, rule-generated
  labels. This is the most important part of the section.
- Split strategy: stratified 70/15/15, seed 42; 5-fold CV; why group split is
  impossible; leakage assertions.
- Data dictionary summary (full version in appendix).

### 4.4 Methodology and architecture (3 pages)

Include:

- **Figure 4 — System architecture** (offline build + online Streamlit process).
- Detection pipeline: preprocessing, features, candidates, calibration, threshold.
- Simulator design: state machine, fault modes and AI4I rules, scenarios, determinism,
  ground truth separation. **Figure 5 — Simulator timeline** for one motor.
- Early-warning design: rolling features, horizon H = 12 ticks, run-level evaluation.
- Alert policy: thresholds, transition, cooldown, dedupe, escalation, ack.
- Agents: three-node LangGraph, evidence-only prompts, deterministic policy first.
- Metrics definitions (brief; full definitions in appendix).
- Leakage controls: split assertions, feature exclusion, scaler fit, ground-truth
  isolation.

### 4.5 Preliminary results (2.5 pages)

Only report what is actually measured by the midway date.

- **Table 2 — Detection model comparison** (5-fold CV + validation): model, PR-AUC,
  ROC-AUC, precision, recall, F1, Brier.
- **Table 3 — Held-out test classification report** at the selected threshold:
  precision, recall, F1, support, per class; plus per-mode one-vs-rest.
- **Figure 6 — Precision-recall curve** (test).
- **Figure 7 — Confusion matrix** (test).
- **Figure 8 — Feature importance** (permutation or SHAP summary).
- Simulator sample: one healthy and one degrading motor, 144 ticks, with onset and
  failure marked.
- Early-warning preliminary table: run detection rate, median lead time, false
  alerts/motor-hour, **labelled "simulation (Tier 2), preliminary"**.
- Latency: p50/p95 scoring time on the development machine.

Add a short "interpretation" paragraph: AI4I is rule-generated, so high scores are
expected; the value is the pipeline and the honest separation of claims.

### 4.6 Prototype (1.5 pages)

- **Figure 9 — Factory overview** (10 motors, counts, banner).
- **Figure 10 — Motor analytics** (trend, assessment, timeline).
- **Figure 11 — Sensor logs + audit** (chart, table, CSV).
- Roles table (viewer/engineer/manager/admin).
- What is real vs. mocked at midway: model connected? alerts real? auth demo?
- Known limitations: browser audio, ephemeral storage, Community Cloud sleep.

### 4.7 Evaluation plan (1 page)

- **Table 4 — Success criteria:** metric, target, data tier, where reported.
- Detection: PR-AUC ≥ 0.80, recall ≥ 0.80 at precision ≥ 0.60, F1 ≥ 0.75.
- Early warning: ≥ 80% runs detected, median lead ≥ 30 min, ≤ 2 false alerts/motor-day.
- Engineering: p95 latency ≤ 150 ms, cold start ≤ 60 s, CI green.
- Agents: 100% schema valid, sampled grounding ≥ 90%, fallback works.
- Usability: reviewer completes 8-step demo unaided.
- Threats to validity: synthetic simulator, rule-generated labels, single dataset,
  small test set, demo auth.

### 4.8 Risks and mitigations (0.5 page)

- **Table 5 — Risk register** (top 6 from SPEC §20), with likelihood, impact,
  mitigation, trigger, owner.

### 4.9 Timeline and next steps (0.5 page)

- **Figure 12 — Gantt** for Weeks 4–6.
- Next 3 weeks: dashboard + deploy (W4), agents + MLOps (W5), final evaluation +
  report + demo (W6).
- Explicit cut order if behind.

---

## 5. Tables to fill

### Table 1 — Dataset summary

| Property | Value |
|---|---|
| Source / licence | AI4I 2020, UCI, CC BY 4.0 |
| Rows / features | 10,000 / 14 |
| Machine types | L 6,000 · M 2,997 · H 1,003 |
| Failure rate | 339 (3.39%) |
| Failure modes | TWF 46 · HDF 115 · PWF 95 · OSF 98 · RNF 19 |
| Missing values | 0 |
| Time / machine ID | None / none usable |

### Table 2 — Detection model comparison

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|
| Dummy (prior) | | | | | | |
| Logistic Regression | | | | | | |
| Random Forest | | | | | | |
| HistGradientBoosting | | | | | | |
| Isolation Forest | | | | | | |

### Table 3 — Test classification report

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Healthy | | | | |
| Failure | | | | |
| Macro avg | | | | |

Per-mode (one-vs-rest): TWF / HDF / PWF / OSF. Add a footnote that RNF (19 positives,
random by design) is excluded from per-mode claims.

### Table 4 — Success criteria

| Area | Metric | Target | Tier | Report section |
|---|---|---|---|---|
| Detection | PR-AUC | ≥ 0.80 | 1 | Results |
| Detection | Recall @ precision ≥ 0.60 | ≥ 0.80 | 1 | Results |
| Early warning | Run detection rate | ≥ 80% | 2 | Results |
| Early warning | Median lead time | ≥ 30 min | 2 | Results |
| Early warning | False alerts | ≤ 2/motor-day | 2 | Results |
| Engineering | Scoring p95 | ≤ 150 ms | — | Results |
| Engineering | Cold start | ≤ 60 s | — | Deployment |
| Agents | Schema validity | 100% | — | Agent evaluation |
| Usability | Demo completed unaided | Yes | — | Demo |

### Table 5 — Risk register (top 6)

| # | Risk | L | I | Mitigation | Trigger |
|---|---|---|---|---|---|
| R1 | AI4I cannot support early-warning claim | H | H | Tiered evidence + simulator label | Report review |
| R2 | Scope creep | H | H | MoSCoW + cut order | Week 4 gate |
| R3 | Cloud sleep/limits | M | M | Precompute + resume + CSV export | Deploy test |
| R4 | LLM cost/outage | M | M | Template fallback | Agent test |
| R5 | Inflated metrics | M | H | PR-AUC + calibration + limitations | Results review |
| R6 | Holiday time loss | H | H | Buffer + early draft | Weekly review |

---

## 6. Figures to produce

| # | Figure | Source | Status |
|---|---|---|---|
| 1 | Class balance | EDA notebook | ☐ |
| 2 | Sensor distributions by type | EDA notebook | ☐ |
| 3 | Correlation heatmap | EDA notebook | ☐ |
| 4 | System architecture | Mermaid export | ☐ |
| 5 | Simulator timeline (one motor) | simulator output | ☐ |
| 6 | Precision-recall curve | evaluation script | ☐ |
| 7 | Confusion matrix | evaluation script | ☐ |
| 8 | Feature importance | explainability script | ☐ |
| 9 | Factory overview screenshot | deployed app | ☐ |
| 10 | Motor analytics screenshot | deployed app | ☐ |
| 11 | Sensor logs + audit screenshot | deployed app | ☐ |
| 12 | Gantt (Weeks 4–6) | plan | ☐ |

Captions must state the data tier: "AI4I test set (real data)" or "simulated replay
(Tier 2)".

---

## 7. Evidence pack (submit alongside or link)

- [ ] Repo URL (tag `midway`)
- [ ] `reports/metrics.json`
- [ ] `reports/figures/*.png` (source files, 300 dpi)
- [ ] MLflow run ID + screenshot
- [ ] Simulator config + one `manifest.json`
- [ ] Dashboard screenshots (or live URL)
- [ ] Risk register
- [ ] Gantt
- [ ] Reference list (BibTeX or consistent style)
- [ ] Word count and page count

---

## 8. Submission checklist

- [ ] Official template followed (headings, fonts, margins, cover page)
- [ ] Page/word limit respected
- [ ] Abstract ≤ 250 words
- [ ] Every figure/table numbered, captioned, referenced in text
- [ ] Every metric traceable to code/JSON
- [ ] Evidence tier stated for every performance claim
- [ ] No "validated early warning" claim on AI4I
- [ ] References complete and consistently formatted
- [ ] Code/repo link included and accessible
- [ ] Spelling/grammar pass; UK/US spelling consistent
- [ ] Plagiarism/similarity check passed
- [ ] PDF naming convention followed
- [ ] Backup copy in cloud storage
- [ ] Submitted before deadline; confirmation screenshot saved

---

## 9. Common pitfalls to avoid

1. Reporting accuracy on a 3.39% positive class. Use PR-AUC and recall.
2. Calling the simulator "real data" or the lead time "validated".
3. Splitting AI4I by Product ID (all IDs are unique) and claiming group split.
4. Showing a dashboard screenshot with fake risk scores as if they were model output.
5. Writing the report in the last week. Use the write-as-you-go schedule.
6. Overstating agent capability. The policy decides; the agent explains.
7. Omitting the data licence and limitations.
8. Submitting without a repo tag and reproducible build command.
