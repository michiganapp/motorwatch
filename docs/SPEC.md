# MotorWatch — Detailed Specification

**Version:** 1.0 (draft for mentor review)
**Date:** 22 Nov 2026
**Author:** Raj
**Programme:** PGP-AIML capstone
**Status:** Proposed — pending the four decisions in `DECISION_LOG.md`

---

## 1. Context

MotorWatch is a reviewer-facing predictive-maintenance proof of concept for a
ten-motor assembly line. It combines:

- a **real, public failure-classification dataset** (AI4I 2020),
- a **reproducible ten-motor replay simulator** that supplies the time dimension
  the dataset lacks,
- a **detection model** and a **separate early-warning model**,
- a **Streamlit operations dashboard** with roles, sensor history, alerts and audit,
- an **MLOps layer** (experiment tracking, model card, drift, controlled retraining),
- an optional **LangGraph explanation layer** that never decides whether to alert.

The capstone must produce two academic deliverables: a **midway report** (end of
Week 3) and a **full report + demo** (end of Week 6). The reports must be honest
about which claims rest on real data and which rest on simulation.

### 1.1 Problem statement

Unplanned motor failure stops a line and is expensive. A useful system must
(a) detect abnormal operation from sensor data, (b) raise an actionable warning
before failure where the data supports it, and (c) make the evidence, model
version and decision path inspectable by an operations manager and a reviewer.
Most student projects stop at a notebook; this capstone must also demonstrate the
operational path: streaming readings → scoring → alert policy → dashboard → audit
→ monitoring → controlled retraining.

### 1.2 Design principles

1. **Honesty over theatre.** Never present a synthetic lead time as field-validated.
2. **Detection and prediction are separate.** Different data, models, metrics and
   report sections.
3. **Deterministic policy, probabilistic model, generative explanation.** The
   alert decision is rule-based and auditable; the LLM only explains and drafts.
4. **Reproducibility.** One command regenerates data, model, metrics and demo.
5. **Reviewer-first.** The deployed URL must work without the developer's Mac and
   without reading the code.

---

## 2. Goals and non-goals

### 2.1 Goals

| ID | Goal | Measure |
|---|---|---|
| G1 | Detect motor failure from sensor readings | PR-AUC and recall targets on held-out AI4I test set (§8.5) |
| G2 | Demonstrate early warning on a documented replay | ≥ 80% of fault runs alerted before failure; median lead ≥ 30 simulated minutes |
| G3 | Give an operations manager a usable console | Reviewer completes the 8-step demo unaided |
| G4 | Make the ML lifecycle visible | MLflow runs, model card, drift panel, retrain comparison |
| G5 | Explain alerts without hallucinating | 100% schema-valid agent output; sampled grounding ≥ 90% |
| G6 | Be reproducible and reviewer-accessible | Fresh clone → running app in ≤ 15 min; public HTTPS URL |

### 2.2 Non-goals (explicitly out of scope)

- Controlling real motors, PLCs, SCADA or safety systems.
- Certified safety, SIL/ISO 13849 compliance, or production-grade authentication.
- Remaining-useful-life (RUL) claims on AI4I — the data cannot support them.
- Always-on background monitoring as a contractual guarantee (see §15.2).
- Real SMS/push notifications, multi-tenant SaaS, mobile apps.
- Jetson Nano or physical sensor integration (future work only).

---

## 3. Scope (MoSCoW)

### 3.1 Must have (MVP — required for a passing submission)

1. Reproducible data pipeline for AI4I 2020 with EDA, data dictionary and leakage checks.
2. Baseline + primary failure-detection model with calibrated probabilities.
3. Ten-motor deterministic replay simulator with documented fault modes and
   ground-truth onset/failure timestamps kept out of model features.
4. Early-warning model on rolling-window features, evaluated on held-out simulated runs.
5. Streamlit app: login/roles, factory overview, motor analytics, sensor logs/charts,
   alerts, audit trail, CSV export.
6. Rule-based alert policy with severity, dedupe, cooldown and acknowledgement.
7. MLflow tracking (local) + exported model card + metrics shown in-app.
8. Drift panel and a **manual, gated** retraining demonstration.
9. Deployed Streamlit Community Cloud URL with precomputed demo data.
10. Midway report, full report, 8–10 minute demo, backup video.

### 3.2 Should have

- SHAP/permutation explanations per prediction.
- LangGraph three-node explanation workflow with template fallback.
- Email outbox (explicit send, no background guarantee).
- Audio alert toggle with browser-gesture limitation handled.
- GitHub Actions running tests and lint.

### 3.3 Could have (stretch)

- Real run-to-failure data (NASA IMS or Paderborn) for a genuine lead-time claim.
- FastAPI inference service as a separately deployed component.
- Always-on VPS deployment with scheduler.
- Remaining-useful-life estimate on run-to-failure data.
- Supabase/Postgres for durable audit history across sessions.

### 3.4 Won't have

- Real motor hardware, Jetson deployment, SMS/push, autonomous maintenance actions,
  production identity provider, regulatory certification.

### 3.5 Cut order if time slips

Cut from the bottom, never the top: optional VPS → real email → audio → user
management page → LLM-backed agents (keep template agents) → multiclass failure-mode
breakdown → SHAP (keep feature importance). **Never cut:** detection model, simulator,
dashboard, evaluation, limitations section.

---

## 4. Users, roles and journeys

### 4.1 Personas

| Persona | Need | Success |
|---|---|---|
| **Reviewer / Viewer** | Understand the system and evidence quickly | Opens URL, completes demo, finds model card and limitations |
| **Operations Manager** | Fleet status, priority alerts, history, acknowledgement | Sees critical motors in < 5 s, reviews trend, acknowledges |
| **Maintenance Engineer** | Investigate a motor, see contributing features, export data | Drills into a motor and gets an evidence-backed recommendation |
| **Administrator** | Manage demo users, audit actions, promote a model | Adds a user, reviews audit, runs gated retrain demo |

### 4.2 Role permissions

| Capability | Viewer | Engineer | Manager | Admin |
|---|---|---|---|---|
| View dashboard, trends, alerts | ✓ | ✓ | ✓ | ✓ |
| Export CSV | ✓ | ✓ | ✓ | ✓ |
| Acknowledge alerts | — | ✓ | ✓ | ✓ |
| Start/pause/reset simulation, inject fault | — | ✓ | ✓ | ✓ |
| Send alert email (if enabled) | — | — | ✓ | ✓ |
| View Agent Activity | ✓ | ✓ | ✓ | ✓ |
| View Audit Trail | — | ✓ | ✓ | ✓ |
| Manage users | — | — | — | ✓ |
| Run/promote retraining demo | — | — | — | ✓ |

### 4.3 Primary reviewer journey (also the demo script)

1. Open HTTPS URL → login as **Reviewer** (read-only).
2. See ten motors, healthy/warning/critical counts and attention banner.
3. Select **M-05** → sensor trends, calibrated risk, assessment.
4. Open **Sensor Logs & Charts** → choose variable → inspect table → export CSV.
5. Observe a warning transition, then a simulated failure; compare timestamps and
   lead time, labelled **simulation**.
6. Open **Alerts & MLOps** → model card, held-out detection metrics, MLflow run ID,
   drift panel, retrain comparison.
7. Open **Agent Activity** → fault analysis, recommendation, notification draft;
   evidence separated from model score and from policy decision.
8. Open **Audit Trail** (as Manager) → see login, ack, fault injection, retrain.

---

## 5. System architecture and repository

### 5.1 Runtime architecture (recommended: single process)

```mermaid
flowchart TD
  subgraph Offline["Offline / build time (Mac or CI)"]
    A[AI4I 2020 CSV] --> B[Validation + EDA]
    B --> C[Preprocessing + features]
    C --> D[Detection model training]
    C --> E[Simulator config]
    E --> F[Replay generation: 10 motors]
    F --> G[Early-warning model training]
    D --> H[MLflow runs + metrics + model card]
    G --> H
    H --> I[Exported artifacts: model.joblib, metrics.json, demo Parquet]
  end

  subgraph Online["Streamlit Community Cloud (single process)"]
    I --> J[Streamlit app]
    J --> K[Session simulator / replay player]
    K --> L[Scoring module]
    L --> M[Alert policy]
    M --> N[Dashboard + audit + alert log]
    L --> O[LangGraph explanation layer]
    O --> N
    M --> P[Email outbox optional]
    N --> Q[Reviewer browser]
  end
```

**Why a monolith:** Streamlit Community Cloud runs one Python process, has no
guaranteed background worker and an ephemeral filesystem. A single process with
precomputed replay data is reliable, free and sufficient for the rubric. A
FastAPI/MLflow/VPS split is documented as an optional extension (§15.3), not the
default.

### 5.2 Repository structure

```text
motorwatch/
├── app.py                          # Streamlit entry + login gate
├── pages/
│   ├── 1_Overview.py
│   ├── 2_Motor_Analytics.py
│   ├── 3_Sensor_Logs.py
│   ├── 4_Alerts_MLOps.py
│   ├── 5_Agent_Activity.py
│   ├── 6_Audit_Trail.py
│   └── 7_Admin.py
├── src/
│   ├── config.py                   # paths, thresholds, seeds, feature lists
│   ├── data/
│   │   ├── load.py                 # CSV/Parquet loading + schema validation
│   │   ├── validate.py             # pandera or hand-written checks
│   │   └── split.py                # stratified splits, leakage assertions
│   ├── features/
│   │   ├── engineering.py          # derived + rolling features
│   │   └── reference.py            # training reference distribution for drift
│   ├── models/
│   │   ├── train_detection.py
│   │   ├── train_early_warning.py
│   │   ├── evaluate.py
│   │   ├── score.py                # shared inference API
│   │   └── retrain.py              # candidate training + comparison
│   ├── simulation/
│   │   ├── config.yaml             # motor types, scenarios, seeds, timing
│   │   ├── generator.py            # state machine + AI4I fault rules
│   │   └── replay.py               # tick player used by the app
│   ├── alerts/
│   │   ├── policy.py               # severity, dedupe, cooldown, escalation
│   │   └── outbox.py               # email draft/send, no background promise
│   ├── agents/
│   │   ├── graph.py                # LangGraph build + fallback
│   │   ├── state.py                # TypedDict schema
│   │   ├── prompts.py
│   │   └── knowledge.py            # curated inspection guidance
│   ├── monitoring/
│   │   ├── drift.py                # PSI/KS, missingness, prediction drift
│   │   └── metrics.py              # latency, alert counts
│   └── auth/
│       ├── authenticate.py         # streamlit-authenticator wrapper
│       └── audit.py                # append-only audit log
├── data/
│   ├── raw/ai4i2020.csv            # gitignored if licence requires; else committed
│   ├── reference/                  # train reference stats, feature schema
│   └── demo/                       # small precomputed replay Parquet
├── models/                         # model.joblib, model_card.json (small)
├── reports/
│   ├── figures/                    # generated EDA/eval figures
│   ├── metrics.json
│   └── mlflow_run_id.txt
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_detection_baselines.ipynb
│   └── 03_early_warning.ipynb
├── tests/
├── scripts/
│   ├── build_all.py                # data → train → evaluate → demo artifacts
│   └── smoke_test.py
├── docs/
├── .github/workflows/ci.yml
├── .streamlit/config.toml
├── requirements.txt
├── pyproject.toml                  # ruff/pytest config
├── .gitignore
└── README.md
```

### 5.3 Module contracts

| Module | Input | Output | Must not |
|---|---|---|---|
| `data.load` | CSV/Parquet path | validated DataFrame | mutate raw file |
| `features.engineering` | raw readings | feature frame | use future rows or ground truth |
| `models.score` | one reading or window + model | calibrated probability, status, top features | read `ground_truth` |
| `simulation.replay` | run config + tick | reading dict | expose failure timestamp to scorer |
| `alerts.policy` | prediction + state | alert decision + severity | call an LLM |
| `agents.graph` | structured state | explanation, recommendation, draft | change score, send email, retrain |
| `monitoring.drift` | recent window + reference | PSI/KS metrics | modify model |

---

## 6. Data specification

### 6.1 Primary dataset — AI4I 2020

| Property | Value |
|---|---|
| File | `ai4i2020.csv` (UCI ML Repository, ID 601) |
| Rows / columns | 10,000 / 14 |
| Sensors | Air temperature (K), Process temperature (K), Rotational speed (rpm), Torque (Nm), Tool wear (min) |
| Machine type | L (6,000), M (2,997), H (1,003) |
| Target | `Machine failure` (0/1), 339 positives = **3.39%** |
| Failure modes | TWF 46, HDF 115, PWF 95, OSF 98, RNF 19 (modes can co-occur) |
| Missing values | 0 |
| Time dimension | **None** — no timestamp, no run ID |
| Machine identity | **None usable** — all 10,000 `Product ID` values are unique |
| Licence | CC BY 4.0 (attribution required) |

Ranges (observed): air 295.3–304.5 K; process 305.7–313.8 K; speed 1168–2886 rpm;
torque 3.8–76.6 Nm; wear 0–253 min.

**Consequences (must appear in the reports):**

1. A random row split is the only defensible split; the "split by machine/run"
   instruction in the old architecture note is **not possible** with this file.
2. Any "lead time" measured on raw AI4I rows would be fabricated. Lead time is
   measured only on the simulator (Tier 2) or optional run-to-failure data (Tier 3).
3. AI4I's labels are generated from deterministic rules on the same five sensors
   (TWF: wear 200–240 min; HDF: temp difference < 8.6 K and speed < 1380 rpm;
   PWF: power < 3500 W or > 9000 W; OSF: wear × torque > 11,000/12,000/13,000
   min·Nm for L/M/H; RNF: 0.1% random). Models can therefore look excellent; this
   is a property of the dataset, not evidence of field performance.

### 6.2 Data dictionary (derived features)

| Feature | Formula | Purpose |
|---|---|---|
| `temp_diff_k` | process − air | HDF signal |
| `power_w` | torque × 2π × rpm / 60 | PWF/OSF signal |
| `wear_torque` | wear × torque | OSF signal |
| `rpm_torque` | rpm × torque | load proxy |
| `type_L/M/H` | one-hot | machine type |
| `wear_ratio` | wear / 240 | normalised wear |
| rolling `*_mean_5/15/60` | mean over last N ticks | early warning |
| rolling `*_std_5/15/60` | std over last N ticks | instability |
| rolling `*_slope_5/15/60` | OLS slope over last N ticks | trend |
| `ewma_*` | α = 0.2 | smoothing |
| `z_*` | (x − baseline mean) / baseline std | drift/severity |

### 6.3 Splits and leakage control

| Dataset | Split | Rule |
|---|---|---|
| AI4I detection | 70% train / 15% validation / 15% test, stratified on `Machine failure`, seed 42 | Test touched once, after model selection |
| AI4I CV | 5-fold stratified on train only | For model selection and variance |
| Simulator | Runs 1–100 train, 101–120 validation, 121–140 test (seeds fixed) | No run or motor trajectory crosses splits |
| Early warning | Train/val/test by **run**, never by row | Prevents adjacent-tick leakage |

Mandatory assertions in `tests/test_leakage.py`:

- train/validation/test indices are disjoint;
- scalers/imputers are fitted on train only;
- model feature list excludes `Machine failure`, all five mode columns, `UDI`,
  `Product ID`, and every ground-truth column;
- rolling features never reference a future tick (shift direction tested);
- simulator scorer receives no `onset_ts`, `failure_ts` or `fault_mode`.

### 6.4 Optional real run-to-failure data (stretch, Tier 3)

Evaluate **NASA IMS** (bearing vibration run-to-failure) or **Paderborn** (bearing
vibration/current, labelled faults) only if Week 4 has spare capacity. If added:

- keep it as a separate experiment with its own sensor set and metrics;
- do not merge its results with AI4I detection metrics;
- report a genuine lead-time distribution only if the run-to-failure sequences and
  failure endpoints are real;
- budget at least 2 days for download, parsing, resampling and evaluation.

---

## 7. Ten-motor replay simulator

### 7.1 Purpose

The simulator supplies a **time dimension, machine identity and ground truth** that
AI4I lacks. It is a test harness for the streaming pipeline, alert policy and
dashboard — not evidence of real-world predictive power.

### 7.2 Configuration

| Parameter | Default | Notes |
|---|---|---|
| Motors | M-01 … M-10 | type sampled L/M/H |
| Simulation step | 5 minutes | one reading per motor per tick |
| Wall-clock tick | 1.6 s | configurable 0.5–5 s; pause/step/reset |
| Run length | 12 h simulated (144 ticks) | ends 12 ticks after failure |
| Sampling jitter | ±2% | realistic irregularity |
| Seeds | run_id → seed | deterministic; stored in Parquet metadata |

### 7.3 Motor state machine

```text
HEALTHY ──(degradation starts)──> DEGRADING ──(rule fires)──> FAILED
   │                                  │
   └──────────(drift scenario)────────┘  (no failure; distribution shift only)
```

Each motor has: type, baseline operating point (sampled from AI4I conditioned on
type), degradation mode, onset tick, failure tick, and a per-tick sensor vector.

### 7.4 Fault modes and generative rules

Use the AI4I generative rules so the simulator is consistent with the dataset:

| Mode | Evolution | Failure condition |
|---|---|---|
| `wear` (TWF) | wear increases at a configurable rate | wear ∈ [200, 240] min |
| `overheat` (HDF) | process temperature rises, speed falls | temp diff < 8.6 K **and** speed < 1380 rpm |
| `overload` (PWF) | torque rises, power leaves normal band | power < 3500 W or > 9000 W |
| `overstrain` (OSF) | wear and torque rise together | wear × torque > 11,000 (L) / 12,000 (M) / 13,000 (H) |
| `random` (RNF) | no precursor | 0.1% per tick (documented as undetectable-by-design) |

**Onset definition:** the tick at which the degradation trend begins (configured,
e.g., 40–70% of the run). **Failure definition:** the tick at which the rule fires.
Both are written to `ground_truth.parquet` and never joined to inference features.

### 7.5 Scenarios

| Scenario | Behaviour | Used for |
|---|---|---|
| `healthy` | noise only, no fault | false-alarm rate |
| `mixed` | 2 critical, 3 warning, 5 healthy at start | default demo |
| `degrade` | every third motor degrades slowly | lead-time demo |
| `drift` | ambient temperature +5 K, speed −10%, no failure | drift panel |
| `inject` | manual step change on M-03 | interactive demo |

### 7.6 Generated artifacts

```text
data/demo/run_<id>/
├── readings.parquet        # tick, motor_id, ts_sim, 5 sensors, scenario
├── predictions.parquet     # model_version, prob, status, top_features
├── alerts.parquet          # severity, message, policy_rule, ack
├── ground_truth.parquet    # motor_id, fault_mode, onset_tick, failure_tick
└── manifest.json           # seed, config hash, git SHA, row counts
```

Size guard: 10 motors × 144 ticks × 30 runs ≈ 43k rows → well under 5 MB Parquet.

### 7.7 Honesty requirements

- Dashboard banner on every simulated view: **"SIMULATED REPLAY — not live plant data."**
- Lead time shown as "simulation lead time", never "validated early warning".
- A "How this is simulated" expander links to the generator config and rules.
- Ground truth is stored separately and excluded from scoring by an automated test.

---

## 8. Machine-learning specification

### 8.1 Two models, two questions

| Model | Question | Data | Output | Primary metric |
|---|---|---|---|---|
| **Detection** | Is this reading associated with a failure? | AI4I (real, tabular) | Calibrated P(failure) + mode probabilities | PR-AUC, recall at precision |
| **Early warning** | Will this motor fail within the next hour of operation? | Simulator (Tier 2) | Calibrated P(failure within H ticks) | Run-level detection rate, lead time, false alerts/motor-hour |

They are trained, evaluated, versioned and reported **separately**. Do not average
their metrics.

### 8.2 Detection model

**Candidates:** DummyClassifier (baseline), Logistic Regression (interpretable
baseline), Random Forest, HistGradientBoosting, XGBoost (optional), Isolation
Forest (unsupervised comparison).

**Primary choice:** HistGradientBoosting or Random Forest, selected on validation
PR-AUC with a preference for the simpler model when within 1 point.

**Pipeline:** median/most-frequent imputer (defensive) → standard scaler for linear
models only → one-hot `Type` → derived features → classifier with `class_weight="balanced"`.
Calibrate with isotonic or Platt on the validation set; report Brier score and a
reliability curve.

**Threshold:** choose on validation to satisfy `recall ≥ 0.80` at the best achievable
precision; store in `config.py`. Also report the default-0.5 operating point for
transparency.

**Multiclass/multilabel:** report per-mode one-vs-rest metrics for TWF/HDF/PWF/OSF;
exclude RNF from per-mode claims (19 positives, random by design) and say so.

**Explainability:** permutation importance globally; SHAP TreeExplainer for the
top-3 contributing features per prediction (cached for demo readings). If SHAP is
cut, use tree feature importances and label them as global, not local.

### 8.3 Early-warning model

**Features:** for each of the five sensors and key derived signals, compute rolling
mean/std/slope over 5, 15 and 60 ticks, EWMA (α = 0.2), and z-score against the
motor's healthy baseline. Add type one-hot and time-of-run (normalised).

**Label:** `y = 1` if a failure occurs within the next `H = 12` ticks (1 simulated
hour), else 0. Also train `H = 6` and `H = 24` for a sensitivity table if time allows.

**Candidates:** Logistic Regression (baseline), Random Forest, HistGradientBoosting.
Primary: HistGradientBoosting with `class_weight="balanced"`; calibrate on validation
runs.

**Training:** one row per tick per motor, grouped by run; early stopping on validation
runs; no shuffling across runs.

**Run-level evaluation:**

- *Detected:* at least one alert at or after onset and before failure.
- *Lead time:* `failure_tick − first_valid_alert_tick`, converted to simulated minutes.
- *False alert:* alert on a healthy run or before onset; report per motor-hour.
- *Missed failure:* no alert before failure.
- Report median, p10 and p90 lead time, detection rate, false-alert rate and a
  per-scenario breakdown.

**Important:** because the simulator and model share the same feature distributions,
these results validate the **pipeline**, not field performance. State this next to
every table.

### 8.4 Targets

| Metric | Minimum acceptable | Stretch |
|---|---|---|
| Detection PR-AUC (test) | ≥ 0.80 | ≥ 0.90 |
| Detection recall @ precision ≥ 0.60 | ≥ 0.80 | ≥ 0.90 |
| Detection F1 (selected threshold) | ≥ 0.75 | ≥ 0.85 |
| Calibration Brier score | ≤ 0.05 | ≤ 0.03 |
| Early-warning run detection rate | ≥ 80% | ≥ 90% |
| Median simulation lead time | ≥ 30 min | ≥ 60 min |
| False alerts (healthy runs) | ≤ 2 per motor-day | ≤ 1 per motor-day |
| Scoring latency p95 | ≤ 150 ms/reading | ≤ 50 ms |
| Dashboard interaction | ≤ 2 s | ≤ 1 s |

Targets are **minimums**, not predictions. Report actual values even when below target,
with an explanation.

### 8.5 Reproducibility

- Seed 42 for splits; per-run seeds for simulation.
- `requirements.txt` pinned; Python 3.11.
- `scripts/build_all.py` runs: validate → split → train detection → generate replay
  → train early warning → evaluate → export artifacts → write metrics JSON.
- Model card records: git SHA, data SHA-256, feature list, hyperparameters, metrics,
  calibration method, threshold, intended use, limitations.
- MLflow logs params/metrics/artifacts and the model signature; `mlruns/` is gitignored,
  selected evidence is exported to `reports/`.

---

## 9. Dashboard and UX specification

### 9.1 Global elements

- **Header:** MotorWatch logo, "Factory Intelligence", environment badge
  (`DEMO — SIMULATED DATA`), logged-in user + role, logout.
- **Navigation:** Overview · Motor Analytics · Sensor Logs · Alerts & MLOps ·
  Agent Activity · Audit Trail · Admin (role-gated).
- **Design tokens:** dark navy background, teal/amber/red status colours, accessible
  contrast (WCAG AA), no colour-only encoding (icon + text + colour).
- **Empty/error states:** explicit messages, no blank panels.
- **Disclaimer footer:** "Proof of concept. Not for safety-critical or autonomous use."

### 9.2 Pages

| Page | Contents | Key interactions |
|---|---|---|
| **Login** | Role selector, username/password, demo-account hint | Sign in, error message |
| **Overview** | 10 motor cards (status, risk, temp, rpm, torque, View History), counts, attention banner, simulation controls, scenario selector, inject-fault, export snapshot | Select motor, pause/step/reset, acknowledge all |
| **Motor Analytics** | Metric tiles, sensor trend chart (temp + risk), assessment, top-3 features, failure-progression timeline with warning→failure interval, ground-truth badge | Motor selector, time-window selector |
| **Sensor Logs** | Motor + variable selectors, line chart, last 100 readings table, CSV export | Export history |
| **Alerts & MLOps** | Alert table with severity/ack, model card, held-out metrics table, PR curve, MLflow run ID, drift panel (PSI/KS), retrain comparison + gated promote | Acknowledge, run retrain (admin), promote (admin) |
| **Agent Activity** | Three tabs/cards: fault analysis, maintenance recommendation, notification draft; evidence table, model score, policy decision, latency, fallback badge | Re-run for selected motor |
| **Audit Trail** | Timestamp, actor, role, action, details | Filter by actor/action |
| **Admin** | Demo users, roles, add user; danger-zone reset | Add/disable user (demo) |

### 9.3 Live-update behaviour

- Use `st.fragment(run_every=...)` (Streamlit ≥ 1.37) or `streamlit-autorefresh` for
  the tick; keep tick work O(10) and cache the model with `@st.cache_resource`.
- Store simulation state in `st.session_state`; never in module globals.
- On page load: if no run is active, load the precomputed `mixed` run and start at
  tick 0. This makes the reviewer experience deterministic and fast.
- Pause automatically when the browser tab is idle for > 5 min (best effort) and
  show "resume" — do not claim continuous monitoring.

### 9.4 Audio alerts (known browser constraint)

Streamlit cannot autoplay audio. Implement a small `components.v1.html` player with
an explicit **Enable sound** button (user gesture); on a critical transition, play a
three-tone chime; warning plays one tone. If the browser blocks audio, show a visual
banner. Include **Test sound** and **Silence 60 s**. Document the limitation in the
README and report.

---

## 10. LangGraph explanation layer (optional but specified)

### 10.1 Role

The agents **explain and draft**; they do not score, decide, send or retrain.
Deterministic policy runs first. If the LLM is unavailable, template output is used
and the UI shows a `fallback` badge.

### 10.2 State schema

```python
class MotorWatchState(TypedDict):
    motor_id: str
    timestamp: str
    features: dict[str, float]
    model_version: str
    failure_probability: float
    risk_score: int
    status: str                 # healthy | warning | critical
    top_features: list[dict]    # name, value, contribution
    evidence: list[str]         # generated from measured values only
    severity: str
    recommended_action: str
    notification_draft: str
    notification_status: str    # not_required | drafted | approved | sent | failed
    agent_trace: list[dict]
    fallback_used: bool
```

### 10.3 Graph

```mermaid
flowchart LR
  S[Scored reading + policy decision] --> A[analyze]
  A --> R[recommend]
  R --> C[compose]
  C --> P{Policy: notify?}
  P -->|yes| O[Outbox / in-app alert]
  P -->|no| L[Log only]
```

| Node | Input | Output | Guardrail |
|---|---|---|---|
| `analyze` | features, score, top features | evidence + uncertainty statement | Must cite measured feature names/values; no root-cause certainty |
| `recommend` | evidence, severity, fault mode | cautious inspection checklist | Curated knowledge base only; no repair commands |
| `compose` | evidence + recommendation | short notification draft | No new numbers; policy decides recipients/severity |

### 10.4 LLM configuration

- Provider abstraction: `LLM_PROVIDER=gemini|groq|none`; key from environment/secrets.
- Temperature 0.2, JSON-schema output, 10 s timeout, 1 retry, response cache keyed by
  `(motor_id, status, rounded score, model_version)`.
- Prompt templates in `src/agents/prompts.py`, versioned.
- Fallback templates produce the same schema without an LLM.
- Log provider, model name, latency, token usage (if available), fallback flag.

### 10.5 Quality checks

- 100% schema-valid outputs (Pydantic validation).
- Sampled grounding audit: every numeric claim in the explanation must match the
  evidence table; target ≥ 90% of sampled outputs.
- Latency p95 ≤ 8 s; fallback ≤ 100 ms.
- Manual red-team prompts: missing features, contradictory readings, extreme values.

---

## 11. Alert policy

| Rule | Definition |
|---|---|
| Status thresholds | healthy `p < 0.40`; warning `0.40 ≤ p < 0.75`; critical `p ≥ 0.75` (initial; recalibrate on validation) |
| Trigger | On status **transition** into warning/critical |
| Cooldown | Warning 30 simulated minutes; critical 10 simulated minutes |
| Dedupe key | `(motor_id, severity, status_episode)` |
| Escalation | Warning → maintenance engineer; critical → manager + engineer |
| Acknowledgement | Required; records actor, role, timestamp |
| Delivery | In-app always; email only via explicit outbox action (demo) |
| Suppression | "Silence 60 s" mutes audio only; visual alerts remain |
| Audit | Every trigger, suppression, ack and send is logged |
| Prohibited | Auto work orders, auto shutdown, unapproved email, LLM-decided severity |

Alert message template: `M-05 CRITICAL — P(failure) 0.83. Evidence: torque 68 Nm
(p95), power 9,400 W (above normal band), wear 212 min. Suggested inspection:
check tool wear and load. [model v1.2.0] [simulated]`.

---

## 12. Storage and audit

### 12.1 Tables (SQLite for session; Parquet for precomputed demo)

```sql
sensor_readings(reading_id PK, ts_utc, ts_sim, motor_id, run_id, scenario,
                temperature_c, rpm, torque_nm, tool_wear_min, source)

predictions(pred_id PK, reading_id FK, model_version, failure_prob, risk_score,
            status, horizon_ticks, top_features_json)

alerts(alert_id PK, ts_utc, motor_id, severity, message, evidence_json,
       policy_rule, status, ack_by, ack_ts)

ground_truth(run_id, motor_id, fault_mode, onset_tick, failure_tick)  -- never joined to inference

audit_log(id PK, ts_utc, actor, role, action, details_json)

agent_runs(id PK, ts_utc, motor_id, state_json, provider, model, latency_ms,
           fallback_used, status)

outbox(id PK, ts_utc, alert_id FK, recipient, subject, body, status, sent_ts)

model_registry(version PK, trained_ts, git_sha, data_sha256, metrics_json,
               threshold, stage, promoted_by, promoted_ts)
```

### 12.2 Retention and environment

- Local: SQLite file under `data/local/` (gitignored).
- Streamlit Cloud: session SQLite in a writable temp dir; precomputed Parquet is
  read-only and committed. Audit history is session-scoped; a **Download audit CSV**
  button provides durable evidence.
- Optional stretch: Supabase/Postgres for cross-session durability; not required.
- No personal data is collected; demo usernames only.

---

## 13. Authentication and roles

- Use `streamlit-authenticator` with hashed passwords in `st.secrets` (never in Git).
- Demo accounts (documented in README, not secrets): `viewer`, `engineer`, `manager`,
  `admin`, each with a distinct demo password. The app shows a clear "demo
  authentication" banner.
- Server-side role checks on every page and action (do not rely on hidden buttons).
- Session timeout 60 min; logout clears state.
- Audit login/logout, page-level admin actions, acks, simulation controls, exports,
  retrain/promote, agent runs.
- Threat model: internet-exposed demo with non-sensitive synthetic data. Do not enter
  real credentials; do not reuse passwords.

---

## 14. MLOps specification

| Capability | Implementation | Evidence |
|---|---|---|
| Experiment tracking | MLflow local (SQLite backend + `mlruns/`) | Run ID, params, metrics, PR curve, confusion matrix, model signature |
| Model registry | MLflow stages `Staging`/`Production` + `model_card.json` | Version, stage, promotion note |
| Model card | JSON + rendered table in app | Intended use, data, metrics, limitations, threshold, git SHA |
| Data validation | Schema/range/null checks at load | Test output + validation report |
| Drift | PSI on 5 sensors + prediction score; KS test; missingness | Drift panel with reference window and thresholds |
| Retraining | `retrain.py` trains candidate on train + simulated drift labels; compares on held-out test | Before/after table; promotion blocked unless metrics improve and admin confirms |
| Monitoring | Latency, alert counts, status distribution, agent fallback rate | Metrics panel + `reports/metrics.json` |
| Lineage | git SHA + data SHA-256 + config hash in model card and run manifest | Reproducibility appendix |

Drift bands: PSI < 0.10 stable; 0.10–0.20 monitor; > 0.20 alert. The `drift`
scenario is the demo trigger. Retraining is **never** automatic.

---

## 15. Deployment

### 15.1 Primary: Streamlit Community Cloud

- GitHub repo connected to Community Cloud; entry point `app.py`.
- `requirements.txt` pinned; `packages.txt` only if a system package is required.
- Secrets in the Community Cloud secrets UI: auth config, optional LLM key, optional
  SMTP credentials.
- Precomputed demo data and model artifact committed (small).
- Cold start target ≤ 60 s; app resumes replay on open.
- Test from a separate browser/session with the Mac offline.
- Document sleep behaviour and the resume-on-open design in the README and report.

### 15.2 Always-on limitation

Community Cloud is **not** an always-on background worker and does not guarantee a
durable filesystem. Therefore:

- no promise of continuous monitoring;
- alerts are generated while the app runs or from precomputed replay;
- email sending is explicit, not scheduled;
- durable audit requires the CSV export or the optional Supabase extension.

If the rubric requires always-on monitoring, use §15.3.

### 15.3 Optional: small VPS (only if required)

Docker Compose on a $5–10/month VPS (Hetzner/Fly/Render) with:

- `streamlit` service (dashboard),
- `api` service (FastAPI `/score`, `/health`),
- `scheduler` service (tick + alert policy),
- SQLite on a mounted volume (or Postgres),
- Caddy for HTTPS.

This is a Week 4 decision gate, not a default. Budget ≤ $10 and document cost.

### 15.4 CI/CD

- GitHub Actions on push/PR: install, `ruff check`, `pytest -q`, build artifacts smoke test.
- Optional: deploy hook to Community Cloud (it auto-deploys from the branch).
- Protect `main`; develop on short-lived branches; conventional commits.

---

## 16. Non-functional requirements

| ID | Requirement | Target |
|---|---|---|
| NFR-01 | Cold start | ≤ 60 s |
| NFR-02 | Tick/render latency | ≤ 2 s for 10 motors |
| NFR-03 | Scoring latency | p95 ≤ 150 ms/reading |
| NFR-04 | Availability | Best effort; documented sleep; demo resumes |
| NFR-05 | Security | HTTPS, hashed demo passwords, secrets outside Git, server-side role checks |
| NFR-06 | Privacy | No personal data; synthetic/demo data only |
| NFR-07 | Accessibility | WCAG AA contrast; status not colour-only; keyboard-operable controls |
| NFR-08 | Cost | $0 baseline; ≤ $10/month if VPS extension |
| NFR-09 | Reproducibility | Fresh clone → app ≤ 15 min; one-command build |
| NFR-10 | Maintainability | Typed module contracts, tests, lint, no notebook-only logic |
| NFR-11 | Browser support | Current Chrome, Safari, Firefox, Edge |
| NFR-12 | Data licence | AI4I attribution; no restricted data in repo |

---

## 17. Functional requirements and acceptance criteria

Priority: **M** must, **S** should, **C** could.

### Data and ML

| ID | P | Requirement | Acceptance criteria |
|---|---|---|---|
| DATA-01 | M | Load and validate AI4I | Schema, ranges, nulls checked; bad file fails with a clear error |
| DATA-02 | M | Produce EDA report | Class balance, distributions, correlations, failure-mode counts, 4+ figures |
| DATA-03 | M | Leakage-safe splits | Disjoint indices; scaler fit on train; test asserted |
| DATA-04 | M | Data dictionary | Every raw and derived feature documented |
| DATA-05 | M | Licence attribution | README/report cite AI4I (CC BY 4.0) |
| ML-01 | M | Detection baseline | Dummy + logistic regression metrics reported |
| ML-02 | M | Primary detection model | RF/HGB trained, calibrated, thresholded |
| ML-03 | M | Detection evaluation | PR-AUC, ROC-AUC, precision/recall/F1, confusion matrix, Brier, PR curve |
| ML-04 | M | Per-mode breakdown | TWF/HDF/PWF/OSF one-vs-rest; RNF caveat |
| ML-05 | M | Explainability | Global importance + top-3 per demo prediction |
| ML-06 | M | Early-warning model | Trained on rolling features; H=12 ticks |
| ML-07 | M | Early-warning evaluation | Run detection rate, lead-time distribution, false alerts/motor-hour |
| ML-08 | M | Model card | Version, git SHA, data hash, metrics, threshold, limitations |
| ML-09 | S | Model comparison | ≥ 3 candidates + unsupervised comparison |
| ML-10 | C | RUL experiment | Only on real run-to-failure data; separate section |

### Simulator

| ID | P | Requirement | Acceptance criteria |
|---|---|---|---|
| SIM-01 | M | Ten motors | M-01…M-10 with types and baselines |
| SIM-02 | M | Deterministic | Same seed → identical readings (golden test) |
| SIM-03 | M | Fault modes | TWF/HDF/PWF/OSF/RNF rules implemented and unit-tested |
| SIM-04 | M | Ground truth separated | `ground_truth` never passed to scorer (test) |
| SIM-05 | M | Scenarios | healthy, mixed, degrade, drift, inject |
| SIM-06 | M | Replay controls | pause, step, reset, speed |
| SIM-07 | M | Precomputed demo | Parquet + manifest committed, < 5 MB |
| SIM-08 | S | Sampling jitter | Configurable, documented |

### Dashboard

| ID | P | Requirement | Acceptance criteria |
|---|---|---|---|
| UI-01 | M | Login + roles | Four roles; unauthorised actions blocked server-side |
| UI-02 | M | Overview | 10 cards, counts, banner, controls, export |
| UI-03 | M | Motor analytics | Trends, metrics, assessment, timeline, lead time |
| UI-04 | M | Sensor logs | Motor/variable select, chart, table, CSV |
| UI-05 | M | Alerts | Table, severity, ack, dedupe/cooldown visible |
| UI-06 | M | MLOps | Model card, metrics, PR curve, drift, retrain |
| UI-07 | M | Audit trail | Login, ack, injection, export, retrain, agent run |
| UI-08 | M | Simulation banner | Visible on every simulated view |
| UI-09 | S | Audio alerts | User-gesture enable, test, silence; visual fallback |
| UI-10 | S | Agent Activity | Three outputs, evidence, fallback badge |
| UI-11 | C | Admin user management | Add/disable demo users |
| UI-12 | C | Dark/light theme | Optional; contrast maintained |

### Agents, alerts, MLOps, security, deployment

| ID | P | Requirement | Acceptance criteria |
|---|---|---|---|
| AGT-01 | S | LangGraph graph | analyze → recommend → compose, typed state |
| AGT-02 | S | Schema validation | Pydantic; 100% valid in tests |
| AGT-03 | S | Grounding | Evidence-only prompts; sampled audit ≥ 90% |
| AGT-04 | S | Fallback | No key/timeout → template output, badge shown |
| AGT-05 | M | Separation of duties | Agent cannot change score/severity/send/retrain (code review + test) |
| ALT-01 | M | Policy engine | Thresholds, transition, cooldown, dedupe, escalation |
| ALT-02 | M | Acknowledgement | Actor, role, timestamp persisted |
| ALT-03 | M | Audit | Every alert event logged |
| ALT-04 | S | Email outbox | Draft/send, status, no background promise |
| MLO-01 | M | MLflow | Runs logged with params/metrics/artifacts |
| MLO-02 | M | Registry | Staging/Production + promotion note |
| MLO-03 | M | Drift | PSI/KS panel with bands |
| MLO-04 | M | Retrain demo | Before/after comparison, gated promotion |
| MLO-05 | M | Metrics export | `reports/metrics.json` consumed by app |
| SEC-01 | M | Secrets | No keys/passwords in Git; `.gitignore` verified |
| SEC-02 | M | Hashed passwords | streamlit-authenticator hash |
| SEC-03 | M | Server-side roles | Test unauthorised action fails |
| SEC-04 | M | Disclaimer | Demo/not-safety-critical notice |
| DEP-01 | M | Public URL | HTTPS, works with Mac off |
| DEP-02 | M | Reproducible deploy | Pinned requirements, build script |
| DEP-03 | M | CI | Tests + lint on push |
| DEP-04 | S | Backup demo | Recorded video + local fallback |
| DOC-01 | M | README | Setup, architecture, demo, limitations |
| DOC-02 | M | Midway report | Submitted per course template |
| DOC-03 | M | Full report | Submitted per course template |
| DOC-04 | M | Demo | 8–10 min, rehearsed, backup video |
| DOC-05 | S | Model card in repo | JSON + rendered section |

---

## 18. Test and QA plan

| Layer | Tests | Tool |
|---|---|---|
| Unit | Feature formulas, fault rules, threshold policy, dedupe, auth roles, alert messages | pytest |
| Data | Schema/ranges/nulls, split disjointness, no future leakage, no ground-truth features | pytest + assertions |
| Model | Metric regression floors, calibration monotonicity, determinism with seed | pytest |
| Simulator | Golden run hash, onset/failure ordering, healthy run has no failure | pytest |
| Integration | Reading → score → policy → alert → audit; agent fallback path | pytest |
| UI | Page loads per role, controls, CSV export, error states | `streamlit.testing.v1.AppTest` |
| E2E smoke | Deployed URL loads, login, overview, motor page | Playwright or manual checklist |
| Performance | 10k scorings, 144-tick replay, dashboard render | benchmark script |
| Security | No secrets in Git, unauthorised action blocked, dependency audit | `git grep`, tests, `pip-audit` |
| Agent | Schema validity, grounding sample, timeout fallback | pytest + manual rubric |

**Definition of done for a feature:** code + test + docs + demo evidence + no
regression in `reports/metrics.json`.

---

## 19. Evidence and claims matrix

Every report claim must map to one row. This table is the antidote to overclaiming.

| Claim | Evidence | Tier | Where reported |
|---|---|---|---|
| "Detects failures with PR-AUC X" | AI4I held-out test set | 1 (real) | Results |
| "Detects mode Y with recall Z" | AI4I one-vs-rest | 1 (real) | Results |
| "Warns N minutes before failure" | Simulator test runs | 2 (simulation) | Results, clearly labelled |
| "False alerts ≤ N per motor-hour" | Healthy simulator runs | 2 (simulation) | Results |
| "Real early warning" | NASA IMS/Paderborn (if done) | 3 (real run-to-failure) | Stretch section |
| "Scoring latency p95 X ms" | Benchmark on target environment | Engineering | Results |
| "Drift detected and retrain improved PR-AUC" | Drift scenario + candidate comparison | 2/engineering | MLOps |
| "Agents explain alerts" | Schema + sampled grounding audit | Engineering | Agent evaluation |
| "Reviewer can use it" | Demo checklist + screenshots | Usability | Demo/appendix |

---

## 20. Risks and mitigations

| # | Risk | L | I | Mitigation | Trigger |
|---|---|---|---|---|---|
| R1 | AI4I cannot support the early-warning claim | High | High | Tiered evidence; simulator labelled; optional IMS | Report review |
| R2 | Scope creep (agents, cloud, auth) | High | High | MoSCoW + cut order; Week 5 cut gate | Week 4 review |
| R3 | Streamlit Cloud limits (sleep, no FS) | Med | Med | Precompute, session state, CSV export, no background promise | Deploy test |
| R4 | LLM cost/latency/outage | Med | Med | Provider abstraction + template fallback | Agent test |
| R5 | Inflated metrics from AI4I rules | Med | High | PR-AUC, calibration, leakage tests, limitations section | Results review |
| R6 | Class imbalance hides poor recall | Med | High | Cost-sensitive threshold, PR curve, per-mode recall | Validation |
| R7 | Holiday/time loss | High | High | Buffer day each week; cut order; midway draft early | Weekly |
| R8 | Report written at the end | High | High | Write-as-you-go; results tables generated by script | Weekly |
| R9 | Auth/security weakness | Med | Med | Demo disclaimer, hashed passwords, secrets, no PII | Security test |
| R10 | Audio blocked by browser | High | Low | Visual fallback + enable gesture | Demo rehearsal |
| R11 | Data licence issue | Low | Med | CC BY 4.0 attribution; no restricted data | Submission |
| R12 | Demo fails live | Med | High | Backup video, local fallback, precomputed run | Rehearsal |

---

## 21. Open decisions (confirm with mentor)

1. **Report dates and templates** — exact midway/full deadlines, page limits, rubric,
   required sections, file naming and submission portal.
2. **Dataset scope** — accept Tier 1 + Tier 2 only, or require real run-to-failure
   (Tier 3) for the early-warning claim?
3. **Hosting** — is Streamlit Community Cloud (sleeping, resume-on-open) acceptable,
   or is always-on required (→ VPS)?
4. **Agents** — is LangGraph required, and is an external LLM API permitted? If not,
   ship deterministic template agents.
5. **Email** — is a real email demonstration required, or is an in-app outbox enough?
6. **Repo visibility** — public or private? AI4I is CC BY 4.0, but course policy may
   require private until grading.

---

## Appendix A — Metric definitions

- **PR-AUC:** area under precision-recall curve; primary for 3.39% positives.
- **Recall:** TP / (TP + FN); fraction of failures caught.
- **Precision:** TP / (TP + FP); fraction of alerts that are real.
- **F1:** harmonic mean of precision and recall.
- **Brier score:** mean squared error of calibrated probabilities; lower is better.
- **PSI:** population stability index between reference and current feature bins;
  < 0.10 stable, 0.10–0.20 monitor, > 0.20 alert.
- **Lead time:** failure timestamp − first valid alert timestamp (simulated minutes).
- **False alerts per motor-hour:** false alerts ÷ (motors × observed hours).
- **Run detection rate:** detected fault runs ÷ fault runs.

## Appendix B — Glossary

| Term | Meaning here |
|---|---|
| Detection | Is this reading associated with a failure? (AI4I) |
| Early warning | Will this motor fail within H ticks? (simulator) |
| Tier 1/2/3 | Real data / documented simulation / real run-to-failure |
| Ground truth | Simulator's onset and failure ticks, hidden from the scorer |
| Policy | Deterministic rules that decide severity, recipients and delivery |
| Agent | LLM-backed explanation/drafting node; never the decision-maker |
| Replay | Precomputed simulator run played back in the app |
| Demo run | Committed Parquet + manifest used for the reviewer experience |
