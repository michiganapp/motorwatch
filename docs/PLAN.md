# MotorWatch — Delivery Plan

**Plan version:** 1.0
**Start:** Mon 23 Nov 2026
**Midway submission:** Mon 14 Dec 2026 (end of Week 3)
**Full report submission:** Mon 4 Jan 2027 (end of Week 6)
**Demo/viva:** week of 4 Jan 2027
**Assumption:** solo developer, ~20–25 focused hours/week, Mac + GitHub + Streamlit
Community Cloud. **Replace these dates with the official course dates before Week 1.**

> If the real midway deadline is earlier (end of Week 2), use the compressed variant
> in §9. If the course allows 8 weeks, insert the stretch work from §8.

---

## 1. Milestones and gates

| # | Milestone | Date | Gate criteria |
|---|---|---|---|
| M0 | Spec + plan agreed | Mon 23 Nov | Decisions in `DECISION_LOG.md` confirmed |
| M1 | Repo, data pipeline, EDA, baseline | Sun 29 Nov | `build_all.py` runs; EDA figures; baseline metrics |
| M2 | Detection model + MLflow + model card | Sun 6 Dec | Calibrated model; held-out metrics; MLflow runs |
| M3 | Simulator + early-warning v1 | Sun 13 Dec | 10-motor replay; lead-time table; **midway report** |
| M4 | Dashboard + deploy | Sun 20 Dec | Public URL; 6 pages; roles; sensor logs |
| M5 | Agents + MLOps + hardening | Sun 27 Dec | Drift, retrain demo, agent fallback, tests |
| M6 | Final evaluation + report + demo | Sun 3 Jan | Frozen results; full report; rehearsal; backup video |

**Hard rule:** no new feature after **Fri 1 Jan**. Only fixes, results, and writing.

---

## 2. Week 1 — Foundation and baseline (23–29 Nov)

| Day | Task | Output |
|---|---|---|
| Mon 23 | Confirm decisions; create repo; `.gitignore`, `requirements.txt`, `pyproject.toml`, CI skeleton; folder structure per SPEC §5.2 | Empty but runnable repo |
| Tue 24 | Load AI4I; schema/range/null validation; data dictionary; commit raw data policy | `src/data/load.py`, `validate.py`, tests |
| Wed 25 | EDA notebook: class balance, distributions by type, correlations, failure-mode counts, 4+ figures | `notebooks/01_eda.ipynb`, `reports/figures/` |
| Thu 26 | **Holiday buffer.** Light: write data section of report from EDA | Report §Data draft |
| Fri 27 | Derived features + preprocessing pipeline; leakage assertions; stratified split | `src/features/engineering.py`, `split.py`, tests |
| Sat 28 | Baselines: Dummy, Logistic Regression, Random Forest, HistGradientBoosting; 5-fold CV; PR-AUC/F1 table | `notebooks/02_detection_baselines.ipynb`, `reports/metrics.json` |
| Sun 29 | Model comparison, calibration, threshold selection; Week 1 review; architecture diagram v1 | Selected model; `reports/figures/pr_curve.png`; `docs/ARCHITECTURE.md` |

**Week 1 DoD:** fresh clone → `python scripts/build_all.py` produces validated data,
splits, baseline metrics and figures without manual steps.

---

## 3. Week 2 — Detection model, MLflow, model card (30 Nov–6 Dec)

| Day | Task | Output |
|---|---|---|
| Mon 30 | Tune primary model; per-mode one-vs-rest metrics; handle imbalance | Metric tables |
| Tue 1 | Calibration (isotonic/Platt); reliability curve; Brier; threshold justification | Calibration figure + config |
| Wed 2 | Explainability: permutation importance + SHAP top-3 for demo readings | Importance plot, `explain.py` |
| Thu 3 | MLflow local tracking; log params/metrics/artifacts/signature; compare runs | `mlruns/`, run IDs, screenshot |
| Fri 4 | `score.py` shared inference API + unit tests; model artifact export | `models/model.joblib` |
| Sat 5 | Model card JSON + rendered table; dataset hash; git SHA; limitations | `models/model_card.json` |
| Sun 6 | Week 2 review; write Methodology + preliminary Results sections; update risk register | Report draft; M2 signed off |

**Week 2 DoD:** one command trains, evaluates, logs to MLflow, writes the model card
and exports the artifact; test set touched once.

---

## 4. Week 3 — Simulator, early warning, **midway report** (7–13 Dec)

| Day | Task | Output |
|---|---|---|
| Mon 7 | Simulator config + state machine; motor baselines; fault rules | `simulation/config.yaml`, `generator.py` |
| Tue 8 | Golden determinism test; onset/failure ordering; healthy-run test; ground-truth separation test | Tests passing |
| Wed 9 | Generate runs 1–140 (train/val/test); Parquet + manifest; size check | `data/demo/`, manifest |
| Thu 10 | Early-warning features + model; train on train runs, tune on val | `train_early_warning.py`, metrics |
| Fri 11 | Evaluation harness: run detection, lead time, false alerts/motor-hour; sensitivity H=6/12/24 | Lead-time table + figure |
| Sat 12 | **Midway report**: assemble all sections, figures, references; internal review | Midway draft PDF |
| Sun 13 | Final proofread, page limit, submission checklist; submit Mon 14 | **Midway report submitted** |

**Week 3 DoD:** midway report contains real baseline numbers, the simulator spec,
preliminary early-warning results (clearly labelled Tier 2), architecture, risks and
updated plan. Evidence pack archived.

---

## 5. Week 4 — Dashboard and deployment (14–20 Dec)

| Day | Task | Output |
|---|---|---|
| Mon 14 | Streamlit shell; auth + roles; session state; design tokens | Login + Overview skeleton |
| Tue 15 | Overview: 10 cards, counts, banner, controls, scenario, inject, export | Working overview |
| Wed 16 | Motor Analytics: trends, metrics, assessment, timeline, lead time | Motor page |
| Thu 17 | Sensor Logs: selectors, chart, table, CSV; audit trail | Logs + audit pages |
| Fri 18 | Integrate scoring + alert policy; status colours; dedupe/cooldown; ack | Alerts page |
| Sat 19 | MLOps page: model card, metrics, PR curve, drift placeholder, retrain stub | MLOps page |
| Sun 20 | Deploy to Community Cloud; test from separate browser with Mac offline; Week 4 review | **Public URL**, M4 |

**Week 4 DoD:** reviewer can complete steps 1–4 and 6 of the demo unaided; no
dependency on local files; cold start ≤ 60 s.

**Decision gate (Sun 20):** if always-on is required by the rubric, start the VPS
variant now; otherwise continue monolith.

---

## 6. Week 5 — Agents, MLOps, hardening (21–27 Dec)

| Day | Task | Output |
|---|---|---|
| Mon 21 | Alert policy finalisation; email outbox (draft/send/status) | `alerts/outbox.py` |
| Tue 22 | LangGraph state + analyze node; prompt + schema; fallback templates | `agents/graph.py`, tests |
| Wed 23 | Recommend + compose nodes; evidence grounding; cache; timeout | Agent outputs |
| Thu 24 | Agent Activity page; fallback badge; sampled grounding audit | Page + audit note |
| Fri 25 | **Holiday buffer.** Light: drift module + PSI/KS panel | Drift panel |
| Sat 26 | Retrain demo: candidate training, comparison, gated promote, model registry update | Retrain workflow |
| Sun 27 | Test pass: unit/integration/UI/security; fix; Week 5 review; cut gate | Green CI, M5 |

**Week 5 DoD:** agents cannot change severity or send mail; drift scenario shows PSI
> 0.2; retrain comparison visible and promotion admin-gated; all must-have tests pass.

**Cut gate:** if behind, cut in the order in SPEC §3.5. Never cut the detection model,
simulator, dashboard or evaluation.

---

## 7. Week 6 — Final evaluation, report, demo (28 Dec–3 Jan)

| Day | Task | Output |
|---|---|---|
| Mon 28 | Freeze code; final held-out evaluation; regenerate all tables/figures | Final metrics JSON |
| Tue 29 | Full report: Results + Discussion + Limitations; fill evidence matrix | Results chapter |
| Wed 30 | Full report: Intro, Related Work, Methodology, Implementation, Ethics, Conclusion | Complete draft |
| Thu 31 | Internal review: numbers vs code, references, figures, page limit, plagiarism check | Reviewed draft |
| Fri 1 Jan | **Feature freeze.** Final report PDF; repo cleanup; README; model card | **Full report submitted** |
| Sat 2 | Demo rehearsal ×2; backup video (5–8 min); reviewer instructions | Video + checklist |
| Sun 3 | Buffer: fix demo issues; final submission checks; M6 | Ready |

**Week 6 DoD:** every claim in the report maps to the evidence matrix; deployed URL
works; backup video exists; demo runs end-to-end twice without failure.

---

## 8. Stretch work (only if 8 weeks or spare capacity)

Priority order:

1. **NASA IMS/Paderborn run-to-failure** (2–3 days) → genuine Tier 3 lead-time claim.
2. **FastAPI service + VPS** (2 days) → always-on, separate inference.
3. **Supabase audit persistence** (1 day) → durable history.
4. **RUL model** on run-to-failure data (2 days).
5. **Docker Compose + Caddy** (1 day) → reproducible self-host.
6. **Playwright E2E** (1 day).

Do not start stretch work before M5 is green.

---

## 9. Compressed variant (midway at end of Week 2)

If the midway report is due **Sun 6 Dec**:

- Week 1: repo + EDA + split + **baseline model** (drop tuning).
- Week 2: detection model + MLflow + **simulator skeleton** + midway report
  (early-warning section becomes "design + preliminary single-scenario result").
- Week 3: simulator + early-warning model + evaluation.
- Week 4: dashboard + deploy.
- Week 5: agents + MLOps + hardening.
- Week 6: final evaluation + report + demo.

The midway report then reports **detection results as final-ish** and early warning as
**design + preliminary**, which is honest and acceptable if stated.

---

## 10. Report schedule (write-as-you-go)

| Week | Writing task | Target |
|---|---|---|
| 1 | Data section + EDA captions | 1,000 words |
| 2 | Methodology (detection) + preliminary results | 1,500 words |
| 3 | Simulator + early warning + architecture; **midway report** | Full draft |
| 4 | Implementation + deployment + dashboard screenshots | 1,500 words |
| 5 | MLOps + agents + testing | 1,500 words |
| 6 | Results, discussion, limitations, conclusion, abstract; **full report** | Complete |

Keep a running `reports/claims.md` with one line per claim and its evidence link. The
final report is assembled, not written from scratch.

---

## 11. Midway report plan (summary)

**Due:** Mon 14 Dec (assumed). **Length:** 10–15 pages excluding references/appendices
(adjust to rubric). **Template:** `docs/MIDWAY_REPORT.md`.

**Must contain:**

1. Problem, motivation, objectives, scope.
2. Related work (PdM, anomaly detection, MLOps, LLM agents) — 8–12 references.
3. Dataset: AI4I description, EDA, **explicit no-time limitation**, licence.
4. Methodology: architecture, detection model, simulator, early-warning design,
   metrics, leakage controls.
5. Preliminary results: baseline + selected detection model table, PR curve,
   confusion matrix, feature importance, simulator sample, early-warning preliminary
   table.
6. Prototype: dashboard screenshots/wireframes, roles, sensor logs, audit.
7. Evaluation plan and success criteria.
8. Risks and mitigations.
9. Updated timeline and next steps.
10. References + appendix (repo link, data dictionary, task split).

**Evidence pack:** EDA figures, metrics JSON, MLflow run screenshot, architecture
diagram, simulator config, dashboard screenshots, risk register, Gantt.

**Submission checklist:** PDF, naming convention, page limit, figures numbered and
captioned, references consistent, code link, plagiarism check, backup copy.

---

## 12. Full report plan (summary)

**Due:** Mon 4 Jan (assumed). **Length:** 25–35 pages excluding appendices (adjust).
**Template:** `docs/FINAL_REPORT.md`.

**Must contain:** abstract; introduction and contributions; related work; data and
governance; architecture; methodology (detection, simulator, early warning, agents,
policy); implementation and deployment; evaluation (detection, early warning,
latency, drift, retraining, agent quality, usability); discussion and threats to
validity; ethics/safety; conclusion and future work; references; appendices (data
dictionary, hyperparameters, extra results, model card, demo script, reproducibility).

**Key tables/figures:** dataset summary; model comparison; classification report;
PR/ROC curves; calibration curve; feature importance; simulator timeline; lead-time
distribution; false-alert table; latency; drift PSI; retrain comparison; agent
grounding audit; architecture; dashboard screenshots; requirements traceability.

---

## 13. Demo plan (8–10 minutes)

| Min | Segment | Evidence |
|---|---|---|
| 0:00 | Problem + scope + tiered evidence disclaimer | 1 slide |
| 0:45 | Architecture and data | Diagram + dataset table |
| 1:45 | Detection results | PR curve, metrics table |
| 3:00 | Live dashboard: overview, M-05, sensor logs, CSV | Deployed URL |
| 5:00 | Warning → failure → lead time (simulated badge) | Timeline |
| 6:15 | Alerts, ack, audit | Alerts + audit pages |
| 7:00 | MLOps: model card, drift, retrain comparison | MLOps page |
| 8:00 | Agents: evidence, recommendation, draft, fallback | Agent Activity |
| 8:45 | Limitations, future work, backup video offer | 1 slide |

**Rehearsal rules:** run twice on the deployed URL, once with the Mac offline; record
a backup video; keep a local `streamlit run app.py` fallback; pre-load the `mixed` run
so the demo never waits for generation.

---

## 14. Weekly cadence and tracking

- **Mon:** 30-min planning; update board; pick 3 outcomes.
- **Daily:** commit; update `reports/claims.md`; 5-line log.
- **Wed:** risk check; if behind, apply cut order immediately.
- **Fri:** demo the week's increment to yourself; record issues.
- **Sun:** review against DoD; tag milestone; write 200 words of report.

**Board columns:** Backlog · This week · In progress · Review · Done · Blocked.
**Definition of done:** code + test + docs + evidence + no metric regression.

---

## 15. Deliverables checklist

| # | Deliverable | Owner | Due | Status |
|---|---|---|---|---|
| 1 | Repo with reproducible build | Raj | W1 | ☐ |
| 2 | EDA + data dictionary | Raj | W1 | ☐ |
| 3 | Detection model + metrics | Raj | W2 | ☐ |
| 4 | MLflow runs + model card | Raj | W2 | ☐ |
| 5 | Simulator + early-warning results | Raj | W3 | ☐ |
| 6 | **Midway report** | Raj | W3 | ☐ |
| 7 | Streamlit dashboard (8 pages) | Raj | W4 | ☐ |
| 8 | Public HTTPS URL | Raj | W4 | ☐ |
| 9 | Agents + drift + retrain demo | Raj | W5 | ☐ |
| 10 | Test suite + CI green | Raj | W5 | ☐ |
| 11 | Final evaluation + figures | Raj | W6 | ☐ |
| 12 | **Full report** | Raj | W6 | ☐ |
| 13 | Demo + backup video | Raj | W6 | ☐ |
| 14 | README + reviewer instructions | Raj | W6 | ☐ |

---

## 16. Time budget

| Workstream | Hours | % |
|---|---|---|
| Data + EDA | 12 | 8% |
| Detection ML | 30 | 20% |
| Simulator + early warning | 30 | 20% |
| Dashboard + deploy | 30 | 20% |
| Agents + MLOps | 20 | 13% |
| Testing + hardening | 10 | 7% |
| Reports + demo | 20 | 13% |
| **Total** | **152** | **100%** |

At ~25 h/week this is ~6 weeks with a small buffer. The holiday weeks are the main
schedule risk; protect the Sunday review and the Week 3 midway draft.
