# Predictive Maintenance Capstone — GitHub & Streamlit Deployment Plan

**Goal:** Deliver a reviewer-accessible website for the MLOps predictive-maintenance capstone while keeping hosting and infrastructure simple and inexpensive.

**Recommended initial hosting:** GitHub + Streamlit Community Cloud. Develop locally on the Mac; deploy from the GitHub repository. The reviewer accesses the deployed app using its URL. The Mac does not need to remain on for the hosted app to be accessible.

> **Scope note:** Community Cloud apps may sleep when idle, and it is not designed as a guaranteed always-on background worker. Design the motor simulator to replay or resume when the app is opened, rather than promising uninterrupted monitoring.

## 1. Simplified Architecture (ASCII)

```text
             Developer (Mac)
                  |
          Git commit / push
                  |
             GitHub repo
                  |
       Streamlit Community Cloud
                  |
       +----------+-----------+
       |          |           |
  Streamlit UI  ML code   LangGraph agents
       |          |           |
       +----------+-----------+
                  |
        10-motor demo simulator
                  |
   Dashboard / events / alerts / metrics
                  |
        Reviewer opens hosted URL
```

## 2. Architecture (Mermaid)

```mermaid
flowchart TD
    A[Developer on Mac] -->|Git push| B[GitHub Repository]
    B --> C[Streamlit Community Cloud]
    C --> D[Streamlit Dashboard]
    C --> E[Motor Simulator: 10 virtual motors]
    C --> F[ML: fault detection and early-warning scoring]
    C --> G[LangGraph agent workflow]
    E --> F
    F --> D
    G --> D
    D --> H[Reviewer via HTTPS URL]
    D --> I[In-app event log and demo alerts]
    F --> J[Metrics and model information]
```

## 3. Streamlit Dashboard Pages

- **Overview:** Ten motors; healthy, warning, and critical counts; high-priority alerts.
- **Motor Details:** Select a motor and view sensor trends, risk score, status, and event timeline.
- **Predictions:** Fault-detection/anomaly results and early-warning results presented separately.
- **ML / MLOps:** Evaluation metrics, experiment/model version information, drift indicators, and retraining demonstration.
- **Agent Activity:** LangGraph fault-analysis, maintenance-recommendation, and notification-preparation outputs, with evidence and status.
- **Event Log:** Timestamped readings, model scores, status changes, simulated fault/failure ground truth, and alert events. Keep predictor inputs separate from future outcome labels to avoid leakage.

## 4. Suggested Repository Structure

```text
predictive-maintenance-capstone/
├── app.py                       # Streamlit entry point
├── pages/
│   ├── 1_Motor_Overview.py
│   ├── 2_Motor_Details.py
│   ├── 3_Predictions.py
│   ├── 4_MLOps.py
│   ├── 5_Agent_Activity.py
│   └── 6_Event_Log.py
├── src/
│   ├── data/                     # Loading, validation, preprocessing
│   ├── features/                  # Feature engineering
│   ├── models/                    # Training and scoring
│   ├── simulation/                 # Virtual motor stream replay
│   ├── agents/                    # LangGraph state and agents
│   ├── monitoring/                 # Drift, quality, metrics
│   └── alerts/                     # Alert policy and message formatting
├── tests/                          # Unit and integration tests
├── data/                            # Small demo/sample data only; large datasets excluded
├── models/                           # Lightweight artifacts as appropriate
├── docs/                              # Architecture, experiment notes, demo guide
├── requirements.txt
├── packages.txt                      # Optional system packages for Streamlit Cloud
├── .streamlit/
│   └── config.toml
├── .github/
│   └── workflows/
│       └── tests.yml                 # Optional GitHub Actions checks
├── .gitignore
└── README.md
```

## 5. Technology Stack

| Layer | Initial choice | Purpose |
|---|---|---|
| Source control | Git + GitHub | Version history, collaboration, reproducibility |
| Dashboard | Streamlit | Reviewer-friendly web UI and interactive charts |
| ML | Python, scikit-learn; compare alternatives if needed | Fault detection and early-warning experiments |
| Agent workflow | LangGraph | Structured fault explanation, maintenance suggestions, notification drafting |
| Experiment tracking | MLflow locally during development; surface selected metrics in app | Experiment and model comparison/version history |
| Data/demo persistence | Lightweight local files or SQLite for demo; evaluate hosted persistence needs | Event log and demo state |
| Deployment | Streamlit Community Cloud | GitHub-connected web deployment |
| CI checks | GitHub Actions (optional) | Run tests/lint on changes |

## 6. Git Workflow

1. Create a private or public GitHub repository (choose visibility based on data, credentials, and course policy).
2. Develop locally on the Mac in a Python virtual environment.
3. Commit in small milestones with descriptive messages.
4. Push to GitHub; connect the repository, branch, and `app.py` to Streamlit Community Cloud.
5. Configure secrets using Streamlit Cloud secrets settings—never commit API keys, passwords, tokens, or private credentials.
6. Test the deployed URL from a separate browser/session and confirm it does not depend on local files or the Mac being running.
7. Use GitHub Actions for tests if time permits.

Example commit sequence:

```text
chore: initialize capstone repository
feat: add dataset validation and preprocessing
feat: add baseline fault detection model
feat: add motor simulation and dashboard overview
feat: add early warning evaluation
feat: add mlflow tracking
feat: add langgraph agent workflow
feat: add monitoring and retraining demo
fix: improve deployment configuration
```

## 7. Hosting Constraints and Cost Control

- Start with Streamlit Community Cloud and avoid AWS/Azure infrastructure unless a demonstrated requirement arises.
- Apps may sleep when idle; the demonstration should gracefully resume/replay its simulation on opening or user interaction.
- Do not assume Streamlit Cloud provides a durable writable filesystem or a continuously running worker. Check current hosting limitations before relying on persistence or background scheduling.
- Keep the initial deployment self-contained: dashboard, demo simulator, inference code, and lightweight agent workflow within the Streamlit app process.
- If always-on simulation, persistent storage, scheduled jobs, or separately hosted API services become necessary, reconsider external hosting at that point.
- Use sample/derived demo data in the hosted app; do not upload restricted dataset content, secrets, or sensitive records.

## 8. Reviewer Experience and Demonstration

The reviewer should be able to open the URL and:

1. See ten virtual motors and their green/yellow/red statuses.
2. Select a motor to inspect its simulated sensor readings and trends.
3. Observe an abnormal pattern, warning, and simulated failure event in the demo timeline.
4. See the warning timestamp compared with the ground-truth failure timestamp and the calculated lead time—only for an evaluation scenario where the data supports it.
5. Review model metrics, version details, drift indicators, and the controlled retraining demonstration.
6. Inspect LangGraph outputs, with agent explanations clearly separated from the ML model's score and from rule-based alert decisions.

## 9. Six-Week Delivery Plan

| Week | Work | Deliverable |
|---|---|---|
| 1 | Dataset comparison and selection; GitHub setup; project skeleton | Data rationale and runnable app shell |
| 2 | Preprocessing, leakage-safe splits, baseline model | Baseline training/evaluation notebook and code |
| 3 | Model comparison, MLflow tracking, prediction logic | Selected model with reproducible metrics |
| 4 | Ten-motor replay simulator and Streamlit dashboard | Interactive motor overview and details |
| 5 | Monitoring, retraining workflow, LangGraph agents, event/alert logs | Integrated demo workflow |
| 6 | Deploy to Streamlit Community Cloud, test reviewer flow, finish report | Public/reviewer URL and final evidence |

## 10. Decisions to Confirm Later

- GitHub repository visibility (public or private, depending on course requirements and data licensing).
- Streamlit Community Cloud deployment settings and app URL.
- Dataset and allowed redistribution of any sample data.
- Whether hosted event history needs durable storage beyond demo-session state.
- Whether notifications remain in-app for the capstone demo or use a real email integration.

## Recommendation

Use **GitHub + Streamlit Community Cloud** for the initial capstone. Build the dashboard, simulator, inference workflow, and lightweight LangGraph agents together for the demo. Add separate cloud infrastructure only if an identified requirement (such as always-on background processing or durable storage) cannot be met by this simple deployment.
