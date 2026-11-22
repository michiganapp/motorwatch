# Review of `spec-details` — Findings and Reuse Plan

**Reviewed:** 22 Nov 2026
**Source:** `.../My Drive/Dr/capstone/spec-details` (plus the parent `capstone` folder)
**Purpose:** decide what to keep, what to fix, and what to ignore before building.

---

## 1. Inventory

| Artifact | Type | Duplicate/version | Use |
|---|---|---|---|
| `ai4i+2020+predictive+maintenance+dataset.zip` (×4 copies) | Data | Identical | **Primary dataset** |
| `predictive_maintenance_architecture.md` (×4 copies) | Architecture | Mac-first variant | Archive |
| `predictive_maintenance_architecture 3.md` / `4.md` | Architecture | Cloud + agents variant (latest) | **Architecture intent** |
| `streamlit_github_deployment_plan.md` (×2) | Deployment | Current | **Deployment intent** |
| `motorwatch_dashboard_*.html` (many copies) | Prototype | v2 → audio → roles → sensor logs → view history | **UX reference only** |
| `predictive_maintenance_dashboard_*.html` | Early prototype | Older, simpler | Archive |
| `mermaid-diagram*.png` (×6) | Diagrams | Two distinct diagrams | Redraw as source |
| `Architecture work continuation.pdf` | Chat transcript | Context | Archive |
| `CR+2025+Combined rebate ac .pdf` | Unrelated | Luxaire HVAC rebates | **Exclude** |

There are 50 files but only ~6 distinct artifacts. Consolidate before building so the
repo does not inherit duplicate/conflicting sources.

---

## 2. What is strong and should be reused

1. **The honesty instinct.** The latest architecture note already warns that Paderborn
   fault classification cannot establish failure timing, and that synthetic scenarios
   must be distinguished from measured ground truth. Keep this as a first-class
   requirement, not a footnote.
2. **The operational scope.** Detection → alerts → dashboard → monitoring → retraining
   is the right end-to-end story for an MLOps capstone. It is more credible than a
   model-only project.
3. **The UX prototype.** The MotorWatch screens already define a coherent information
   architecture: overview, motor analytics, sensor logs, alerts, audit, user management,
   view history, audio alerts. Reuse the layout and interactions in Streamlit.
4. **The sensor set.** The prototype's temperature/RPM/torque/tool-wear variables match
   AI4I exactly, which makes the simulator and dashboard coherent.
5. **The deployment pragmatism.** The Streamlit Community Cloud plan correctly identifies
   sleep, ephemeral storage and background-worker limits. Keep those constraints in the
   design and the report.

---

## 3. What must be fixed

### 3.1 Dataset vs. claim mismatch (critical)

- The architecture note names **Paderborn / NASA IMS**, but the folder contains **AI4I
  2020** only.
- AI4I has **no timestamps** and **no reusable machine IDs** (all 10,000 `Product ID`
  values are unique).
- Therefore the "split by machine/run" instruction is impossible, and any lead-time
  claim from AI4I rows would be fabricated.
- **Fix:** adopt the three-tier evidence model (real detection, simulated early warning,
  optional real run-to-failure) and state it in every report.

### 3.2 Deployment contradiction (high)

- `predictive_maintenance_architecture 3.md` says "always-on cloud service" with
  FastAPI + MLflow + LangGraph.
- `streamlit_github_deployment_plan.md` says Community Cloud, which sleeps and has no
  durable filesystem.
- **Fix:** choose the monolith first; document sleep/resume; make always-on a Week 4
  decision gate with a VPS option.

### 3.3 Prototype logic is not production logic (high)

- Risk scores are hand-written drift formulas (`risk + drift + noise`), thresholds are
  arbitrary (40/75/95), and failure is a threshold crossing.
- Auth is a shared `demo123` passcode.
- Sensor logs live in browser memory.
- **Fix:** keep the UX, replace every number with model output or a documented
  simulator rule; hashed passwords; session SQLite + CSV export.

### 3.4 Unsupported "lead time" in the prototype (high)

- The prototype computes "warning → failure interval" from its own simulated thresholds.
- It does label this as simulation, which is good, but the wording must be stronger:
  "simulation lead time, not validated predictive performance".
- **Fix:** keep the label; add the tier badge and the evidence matrix.

### 3.5 Agent layer under-specified (medium)

- The note lists three agents but no provider, state schema, guardrails, fallback,
  latency or evaluation.
- **Fix:** specify LangGraph state, JSON schema, evidence-only prompts, deterministic
  policy, template fallback, and an agent evaluation table.

### 3.6 MLOps claims exceed the hosting model (medium)

- "MLflow registry" and "retraining trigger" imply a hosted service.
- Community Cloud cannot host MLflow or a scheduler.
- **Fix:** MLflow local + exported model card/metrics; retraining is a manual, gated
  demo; drift panel reads precomputed/current window.

### 3.7 Success criteria are qualitative (medium)

- "Measurable early warning" is stated but no numeric targets.
- **Fix:** PR-AUC, recall at precision, F1, Brier, lead time, false alerts/motor-hour,
  latency, cold start, agent grounding — all with targets and tiers.

### 3.8 Housekeeping (low)

- Four copies of the dataset and architecture docs, eight copies of some HTML files.
- An unrelated Luxaire rebate PDF.
- No single source of truth for architecture or requirements.
- **Fix:** this `motorwatch/` folder is the source of truth; archive the rest.

---

## 4. Reusable details from the prototype

| Prototype element | Reuse in Streamlit | Change |
|---|---|---|
| Dark navy visual language, status colours | Yes | Keep WCAG AA contrast |
| 10 motor cards with risk/temp/rpm/torque | Yes | Risk = calibrated model probability |
| Attention banner | Yes | Drive from policy state |
| Scenario selector (mixed/normal/degrade) | Yes | Add `drift` and `inject` |
| Pause/step/reset, inject fault | Yes | Role-gated |
| Sensor trend (last 40) | Yes | Plotly, selectable window |
| Failure progression timeline | Yes | Add ground-truth badge + lead time |
| Sensor logs table + variable chart + CSV | Yes | Session SQLite/Parquet |
| Alert log + acknowledge | Yes | Add dedupe/cooldown/escalation |
| Audit trail | Yes | Add role and action details |
| User management | Yes (optional) | Hashed demo users, admin only |
| Audio alerts | Yes | User-gesture enable; visual fallback |
| View History button | Yes | Deep-link to motor logs |
| `demo123` auth | No | Replace with hashed credentials |
| Hand-written risk formula | No | Replace with model/simulator |
| Browser-memory logs | No | SQLite + Parquet + CSV |

---

## 5. Gaps to fill in the new spec

1. Exact simulator definition (state machine, fault rules, onset/failure, determinism).
2. Early-warning label definition and run-level metrics.
3. Calibration and threshold-selection policy.
4. Leakage tests and ground-truth isolation.
5. Alert policy (dedupe, cooldown, escalation, ack).
6. Storage schema and audit model.
7. Auth and role matrix.
8. Agent state schema, guardrails and fallback.
9. Drift metrics and retraining gate.
10. Numeric success criteria and evidence tiers.
11. Report outlines and submission checklists.
12. Scope cut order and weekly schedule.

All of these are now in `SPEC.md`, `PLAN.md`, `MIDWAY_REPORT.md` and `FINAL_REPORT.md`.

---

## 6. Recommended disposition

| Action | Artifacts |
|---|---|
| **Keep and use** | `ai4i2020.csv`, latest architecture note (as intent), deployment plan (as intent), one copy of the latest MotorWatch HTML, mermaid diagrams |
| **Archive** | Older architecture variants, early dashboard mockups, chat transcript |
| **Exclude** | Luxaire rebate PDF |
| **Replace** | Prototype risk logic, auth, browser storage, unsupported claims |
| **Create** | Repo scaffold, simulator, models, tests, reports, deployment |

The new `motorwatch/` folder is the single source of truth from here.
