# Decision Log

Status: **Proposed** unless marked **Accepted**.
Review this file with the mentor before Week 1 starts. Each decision records the
choice, the alternatives, and the consequence, so the reports can justify it later.

> **28 Nov 2026 update (accepted).** The capstone problem statement and the
> supplied `interim/engine_data.csv` define the official dataset: six engine
> sensors and binary `Engine Condition` (0 = healthy, 1 = faulty). Both
> submissions now use `data/engine_data.csv`. The AI4I pipeline below is retained
> as an earlier prototype/benchmark, not as the submitted evidence. Hosting for
> the final rubric is **Streamlit Community Cloud**; GitHub Codespaces is only a
> cloud IDE for development and the viva. See `SUBMISSION_PLAN.md`.

---

## D1 — Dataset scope: official engine data (AI4I retained as prototype)

**Status:** Accepted (revised 28 Nov 2026)
**Decision:** Use the official `engine_data.csv` as the real dataset for both
submissions. Retain the AI4I work as a prototype and possible appendix benchmark.
Evaluate early warning on a documented ten-motor replay simulator, since neither
dataset has timestamps; treat NASA IMS/Paderborn run-to-failure data as an
optional stretch (Tier 3).
**Why:** The problem statement names six engine sensors and `Engine Condition`,
and the supplied CSV matches that schema. AI4I has different sensors and a 3.39%
failure rate, so submitting it would answer a different question. Both files lack
timestamps, so neither can support a lead-time claim; pretending otherwise would
be the biggest integrity risk in the project.
**Alternatives:**
- (a) Use NASA IMS/Paderborn as primary — real run-to-failure, but different sensors,
  heavier preprocessing, and more time than the six-week budget allows.
- (b) Use AI4I and claim lead time from randomly ordered rows — **rejected as
  fabricated**.
- (c) Synthesise a time series and present it as real — **rejected**.
**Consequences:** the reports must use a three-tier evidence table; the simulator is a
first-class deliverable, not a toy; the final report cannot claim field-validated early
warning.

---

## D2 — Hosting: Streamlit Community Cloud (Codespaces for development)

**Status:** Accepted (revised 28 Nov 2026)
**Decision:** Ship a single-process Streamlit app on Community Cloud, with precomputed
Parquet replay data, session SQLite and a CSV audit export. Add a FastAPI/VPS variant
only if the rubric requires always-on background monitoring.
**Why:** free, GitHub-connected, reviewer-accessible, and sufficient for a demo. The
existing architecture note asks for an always-on cloud service, but the deployment plan
correctly notes that Community Cloud sleeps and has no durable filesystem. Promising
always-on on a free tier would be misleading.
**Alternatives:**
- (a) FastAPI + Streamlit + MLflow + scheduler on a $5–10/month VPS — genuinely
  always-on, but more moving parts and cost.
- (b) Render/Fly free tiers — still sleep; no advantage over Community Cloud.
- (c) Run on the Mac — **rejected**: reviewer experience would depend on the Mac.
**Consequences:** the demo must resume replay on open; no background email guarantee;
the README and report must document the limitation; the VPS path is a Week 4 decision
gate, not a default. **Codespaces is explicitly not the submitted host**: its
forwarded URL is temporary and requires a GitHub session, so it cannot satisfy the
rubric's "Streamlit Community Cloud link + screenshot" criterion. Hugging Face is
also not used.

---

## D3 — ML stack: scikit-learn primary, MLflow local

**Status:** Proposed
**Decision:** Python 3.11, pandas/NumPy, scikit-learn (HistGradientBoosting/Random
Forest), Plotly, MLflow local for tracking, joblib artifacts. XGBoost optional.
**Why:** reproducible, free, well understood, and adequate for 10k tabular rows. MLflow
gives credible experiment tracking without hosting a server.
**Alternatives:**
- (a) PyTorch/TensorFlow — unnecessary for tabular data; harder to explain.
- (b) Hosted MLflow — extra infrastructure and cost.
- (c) Notebook-only — **rejected**: not testable or deployable.
**Consequences:** MLflow runs are local; selected evidence (metrics, figures, run IDs)
is exported into the repo and shown in the app. The model card carries the lineage.

---

## D4 — Early-warning design: rolling features + simulator ground truth

**Status:** Proposed
**Decision:** A separate HistGradientBoosting model on rolling mean/std/slope/EWMA/z-score
features predicts failure within H = 12 simulated ticks (1 hour). Evaluate at run level
(detection rate, lead time, false alerts per motor-hour) on held-out simulator runs.
**Why:** simple, explainable, and matches the operational question. It also keeps
detection and prediction metrics separate.
**Alternatives:**
- (a) RUL regression — needs real run-to-failure data; overkill here.
- (b) LSTM/transformer — more complexity, less explainable, no data advantage.
- (c) Threshold-only rules — no learning; weaker capstone contribution.
**Consequences:** the simulator's fault rules must be documented and tested; the model
must never see `onset_tick`/`failure_tick`; the report must label results as Tier 2.

---

## D5 — Agents: optional LangGraph explanation layer with template fallback

**Status:** Proposed
**Decision:** Implement a three-node LangGraph workflow (`analyze` → `recommend` →
`compose`) that consumes model evidence and policy decisions. Provider abstraction
(Gemini/Groq/none), JSON-schema output, 10 s timeout, cache, and deterministic template
fallback. The agent never changes severity, sends email, or retrains.
**Why:** demonstrates the requested agentic layer without letting it become the
prediction engine or a safety risk. The fallback keeps the demo working offline.
**Alternatives:**
- (a) No agents — simpler, but loses a differentiator the architecture notes ask for.
- (b) Agents decide alerts — **rejected**: unauditable and unsafe.
- (c) Local Ollama only — heavy for Community Cloud; not viable there.
**Consequences:** the app must show a `fallback` badge; the report needs an agent
evaluation table (schema validity, grounding sample, latency); the LLM key is optional.

---

## D6 — Auth: demo accounts with hashed passwords and roles

**Status:** Proposed
**Decision:** `streamlit-authenticator` with four demo roles, hashed passwords in
Streamlit secrets, server-side checks, 60-min session, audit log. Clear "demo
authentication" banner.
**Why:** the prototype's `demo123` passcode is not acceptable even for a demo; hashed
credentials and role checks are cheap and show security awareness.
**Alternatives:**
- (a) No auth — simpler, but the prototype already established roles and audit.
- (b) Full OAuth/SSO — out of scope and adds setup friction for reviewers.
- (c) Plain-text passwords in code — **rejected**.
**Consequences:** secrets must be configured in Community Cloud; README documents demo
accounts; no real personal data is stored.

---

## D7 — Storage: Parquet replay + session SQLite + CSV export

**Status:** Proposed
**Decision:** Commit small precomputed Parquet runs and a model artifact; use SQLite in
a writable temp dir for session state; provide CSV export for audit and sensor history.
Optional Supabase for durable history.
**Why:** Community Cloud has an ephemeral filesystem. Precomputed replay makes the demo
fast and deterministic; SQLite keeps the code realistic; CSV export gives the reviewer
durable evidence.
**Alternatives:**
- (a) Regenerate the simulation on every page load — slower and less deterministic.
- (b) Hosted Postgres — extra setup; optional stretch.
- (c) Browser memory only — **rejected**: loses history and audit.
**Consequences:** the report must state that audit history is session-scoped; the
"Download audit CSV" button is part of the demo.

---

## D8 — Scope: detection + simulator + dashboard are non-negotiable

**Status:** Accepted (recommended)
**Decision:** The must-have set is the detection model, simulator, early-warning
evaluation, dashboard, alert policy, model card, drift/retrain demo and deployment.
Agents, email, audio and user management are should/could.
**Why:** the capstone is graded on the end-to-end path and honest evaluation, not on the
number of technologies.
**Consequences:** the cut order in SPEC §3.5 is applied without debate when a week
slips. Never cut evaluation or limitations.

---

## D9 — Report strategy: write-as-you-go, tiered claims

**Status:** Accepted (recommended)
**Decision:** Draft report sections weekly; generate metrics/figures from scripts; keep
a `claims.md` mapping each claim to evidence and tier; assemble the final report from
these artifacts.
**Why:** the biggest schedule risk is writing at the end; the biggest integrity risk is
an unsupported claim.
**Consequences:** each week has a 200-word writing task; the midway report is a
by-product of Week 3 work, not a separate project.

---

## Open questions for the mentor

| # | Question | Why it matters | Default if no answer |
|---|---|---|---|
| Q1 | Exact midway and final deadlines, page limits, template and rubric? | Drives the whole schedule and page budget | Use the dates and lengths in `PLAN.md` |
| Q2 | Is simulated early warning acceptable, or is real run-to-failure data required? | Determines whether NASA IMS/Paderborn becomes mandatory | Tier 1 + Tier 2, optional Tier 3 |
| Q3 | Is always-on hosting required? | Decides Streamlit Cloud vs. VPS | Community Cloud + resume-on-open |
| Q4 | Is LangGraph required, and is an external LLM API allowed? | Scope and cost of the agent layer | LangGraph + Gemini/Groq + template fallback |
| Q5 | Is a real email demonstration required? | SMTP setup and demo flow | In-app outbox + optional email |
| Q6 | Public or private GitHub repo? | Data licence and course policy | Private until grading, then public |
| Q7 | Is a physical/Jetson demo expected? | Major scope change | No; documented as future work |
| Q8 | Preferred report style (IEEE/APA) and reference manager? | Formatting consistency | IEEE numeric, BibTeX |
| Q9 | Which GitHub account should own the repo? Prior course repos use `michiganapp`; `gh` is authenticated as `oneteamus` with read-only access to those repos. | Needed before pushing and deploying | Need `michiganapp` credentials, or approval to create under `oneteamus` |

---

## Change log

| Date | Change | By |
|---|---|---|
| 22 Nov 2026 | Initial decisions D1–D9 and open questions Q1–Q8 | Raj |
