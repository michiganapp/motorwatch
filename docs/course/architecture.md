# MLOps Predictive Maintenance — Capstone Architecture

**Scope:** Six-week, Mac-first proof of concept. Ten virtual motors, real historical sensor datasets, live replay, predictive alerts, and measurable early warning. Jetson Nano and physical motors are optional future extensions.

## Architecture (ASCII)

```text
  Public datasets (Paderborn / NASA IMS candidate)
                  |
       Clean / label / split
                  |
     Feature engineering + train
                  |
       Evaluate + MLflow registry
                  |
          FastAPI inference <------ Ten-motor stream simulator
                  |
          Predictions + events
           /       |         \
   Streamlit     Alerting    Monitoring
   dashboard     email       drift / latency
                              |
                       Retraining trigger
                              |
                         Train + validate
```

## Architecture (Mermaid)

```mermaid
flowchart TD
  A[Public historical sensor data] --> B[Preprocessing and feature extraction]
  B --> C[Time-aware training and validation]
  C --> D[MLflow experiment tracking and model registry]
  D --> E[FastAPI inference service]
  F[Simulator: 10 virtual motors] --> E
  E --> G[Streamlit dashboard: green / yellow / red]
  E --> H[Alert service: email first; SMS/push optional]
  E --> I[Prediction and event log]
  I --> J[Monitoring: drift, latency, quality]
  J --> K{Retrain required?}
  K -->|Yes| C
  K -->|No| J
  F --> L[Simulated fault onset and failure ground truth]
  L --> M[Lead-time and detection evaluation]
  I --> M
```

## Data and simulation

1. Evaluate Paderborn (bearing faults, vibration/current) and NASA IMS (bearing run-to-failure) for licensing, labels, sensor channels, and temporal continuity. Do not assume an openly licensed ABB dataset.
2. Train on historical measurements. Split by machine/run where possible to prevent leakage.
3. Replay held-out recordings with event timestamps as simulated live streams. Add clearly labeled synthetic perturbations for controlled demonstrations.
4. For each motor, publish motor_id, event_time, vibration features, temperature/current/RPM only where genuinely measured or explicitly simulated, model_version, anomaly_score, and status.
5. Keep fault onset and failure timestamps in a separate ground-truth event log, not exposed to the predictor.

## Prediction and proof

- **Detection:** identify anomalous or faulty operation.
- **Early warning:** raise an alert before a known failure endpoint, where the dataset supports one.
- **Proof:** show an event timeline: normal → warning → critical → failure, with alert timestamp and ground-truth failure timestamp.
- **Metrics:** precision, recall, F1, false alerts per motor-hour, inference latency, and warning lead time = failure timestamp − first valid alert timestamp.
- **Important limitation:** Paderborn fault-classification data alone does not establish future failure timing. Use run-to-failure sequences such as NASA IMS for honest early-warning evaluation; do not present fabricated failures as independently validated predictions.
- Choose alert thresholds using validation data; test once on held-out runs.

## Components and deployment

| Component | Initial choice | Role |
|---|---|---|
| Training | Python, scikit-learn | Baseline anomaly/fault model |
| Tracking | MLflow | Experiments, metrics, versions |
| Streaming | Python async generator / HTTP | Replay 10 streams |
| Serving | FastAPI | Scoring endpoint |
| Dashboard | Streamlit | Status, trends, alert timeline |
| Storage | SQLite / local Parquet | Predictions, labels, audit log |
| Monitoring | Python jobs | Drift, data quality, latency |
| Alerts | Email | Notification demonstration |
| Packaging | Python virtual environments; Docker optional | Reproducibility |

All components can run on the Mac. Jetson Nano can later replay or score one stream as an edge-node extension; it cannot replace a physical sensor or motor.

## Six-week implementation

| Week | Deliverable |
|---|---|
| 1 | Dataset comparison, selected dataset, success criteria, repository |
| 2 | Cleaning, features, leakage-safe splits, baseline model |
| 3 | MLflow, versioned model, FastAPI endpoint |
| 4 | Ten-motor replay simulator and live dashboard |
| 5 | Alerts, drift/quality monitoring, controlled retraining |
| 6 | Held-out evaluation, lead-time proof, rehearsed demo, report |

## Demo script

1. Start 10 virtual motors with green/yellow/red overview.
2. Select one motor and show historical readings replaying in real time.
3. Observe the model issue a timestamped warning without access to future failure labels.
4. Continue replay until recorded failure; display actual warning lead time.
5. Show false-positive/recall results on held-out runs and MLflow model version.
6. Introduce a documented input-distribution shift; demonstrate monitoring and a controlled model update.

## Open decisions

- Final dataset and usage rights.
- Fault-classification-only versus run-to-failure primary evaluation.
- Whether email alert delivery is necessary or an in-app alert log suffices.
- Mac architecture/OS and availability of Docker.
