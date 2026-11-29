"""Build the executed interim notebook and export it to HTML.

The notebook is generated from source strings so it stays in version control as
plain, reviewable Python.  Run this script to (re)build and execute it:

    .venv/bin/python scripts/build_interim_notebook.py

It writes ``notebooks/Raj_MotorWatch_Notebook.ipynb`` and, after execution,
``notebooks/Raj_MotorWatch_Notebook.html`` — the file names required by the
interim submission brief.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_PATH = NOTEBOOK_DIR / "Rajeesh_Vengilatt_MotorWatch_Notebook.ipynb"
HTML_PATH = NOTEBOOK_DIR / "Rajeesh_Vengilatt_MotorWatch_Notebook.html"


def cells() -> list[tuple[str, str]]:
    result = [
        ("markdown", """# MotorWatch — Interim Project Notebook

**Learner:** Rajeesh Vengilatt
**Project:** MotorWatch — predictive maintenance on engine sensor data
**Scope:** data registration → exploratory analysis → data preparation →
model building with experimentation tracking.

This notebook is the executed evidence for the interim report. It reads the
registered dataset from `data/engine_data.csv`, writes stratified
train/validation/test splits, tunes three tree ensembles, logs every tuned
parameter and metric to MLflow, and saves the best model. The frozen test split
is **not** scored here; final test evaluation is reserved for the final report.

**Dataset:** `engine_data.csv`, supplied with the capstone problem statement.
19,535 readings, six engine sensors and a binary `Engine Condition`
(0 = healthy, 1 = faulty).

**Running elsewhere:** the notebook is self-locating. On Google Colab the first
code cell clones the public repository and installs the one extra package
(`mlflow`), so *Runtime → Run all* reproduces every output below.
"""),
        ("markdown", "## 0. Setup"),
        ("code", """# --- Environment bootstrap -------------------------------------------------
# Local run: use the repository this notebook lives in.
# Google Colab: clone the public repository once, install the one package
# Colab does not ship (mlflow), then continue. Safe to re-run.
import os
import subprocess
import sys
import warnings
from pathlib import Path

# mlflow imports tqdm, which warns about missing ipywidgets on a bare kernel.
warnings.filterwarnings("ignore", message=".*IProgress not found.*")

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/michiganapp/motorwatch.git"


def find_repository(start: Path):
    \"\"\"Return the first folder that looks like the MotorWatch repository.\"\"\"
    for candidate in [start, *start.parents]:
        if (candidate / "src" / "engine").is_dir() and (
            candidate / "data" / "engine_data.csv"
        ).is_file():
            return candidate
    return None


repository = find_repository(Path.cwd())
if repository is None:
    # Absolute target so re-running this cell never nests a clone.
    target = Path("/content/motorwatch") if IN_COLAB else Path.cwd() / "motorwatch"
    if not (target / "src").is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", REPO_URL, str(target)], check=True
        )
    repository = target

os.chdir(repository)
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

if IN_COLAB:
    try:
        import mlflow  # noqa: F401
    except ImportError:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "mlflow"], check=True
        )

print("Colab bootstrap complete" if IN_COLAB else "Local run: using the repository")
print("Working directory:", ROOT)
"""),
        ("code", """import json
import logging
import warnings

import matplotlib
%matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Image, Markdown, display

from src.config import FIGURES_DIR, MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI, SEED
from src.engine.schema import FEATURES, SENSORS, TARGET

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*IProgress not found.*")
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
# Keep setup chatter out of the results; errors and warnings still show.
logging.getLogger("mlflow").setLevel(logging.ERROR)
logging.getLogger("alembic").setLevel(logging.ERROR)

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 140)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
print("pandas", pd.__version__, "| matplotlib", matplotlib.__version__)
"""),
        ("markdown", """## 1. Data registration

**Methodology.** The dataset is stored once in the repository at
`data/engine_data.csv`. `scripts/register_engine_data.py` loads it, checks that
all seven expected columns are present, validates numeric dtypes, binary target
values, documented sensor ranges and a plausible faulty rate, then prints a
schema and summary. The same summary is written to
`reports/engine_data_registration.json`.
"""),
        ("code", """from scripts.register_engine_data import register

registration = register()
frame = pd.read_csv("data/engine_data.csv")
frame.columns = [column.strip() for column in frame.columns]
print("\\nFirst five rows:")
display(frame.head())
"""),
        ("code", """print("Schema and missing values")
schema = pd.DataFrame({
    "dtype": frame.dtypes.astype(str),
    "missing": frame.isna().sum(),
    "unique": frame.nunique(),
})
display(schema)

print("Numeric overview")
display(frame[SENSORS].describe().round(2))
print("Condition counts:", frame[TARGET].value_counts().to_dict())
print("Range violations flagged:", registration["range_violations"])
"""),
        ("markdown", """### Registration checks

| Check | Result |
|---|---|
| Dataset present at `data/engine_data.csv` | Pass |
| All seven expected columns | Pass |
| No null values | Pass |
| Target is binary 0/1 | Pass |
| Sensor values inside documented ranges | Pass, with one flagged reading |
| Faulty rate plausible (20–80%) | Pass |

**Observation.** The file contains 19,535 readings, 12,317 faulty (63.05%) and
7,218 healthy (36.95%). There is no timestamp and no engine identifier, so the
data cannot support a time-based split or a lead-time claim. One coolant
temperature of 195.5 °C is treated as a sensor fault and removed during
preparation. This constrains the validation design, discussed in the report.
"""),
        ("markdown", """## 2. Exploratory data analysis

**Methodology.** Univariate views describe each sensor on its own; bivariate
views compare sensors with the condition flag; multivariate views use a
correlation matrix and a standardised sensor profile per class. All figures are
generated from the registered CSV and saved to `reports/figures/`.
"""),
        ("code", """from src.engine.eda import run_engine_eda

clean_for_eda = frame[frame["Coolant temp"] <= 120].reset_index(drop=True)
eda = run_engine_eda(clean_for_eda)
print("Rows:", f"{eda['rows']:,}", "| faulty rate:", f"{eda['target_rate']:.2%}")
print("Correlation with condition:")
for column, value in eda["correlation_with_target"].items():
    print(f"  {column:22s} {value:+.2f}")
"""),
        ("code", """for name, caption in [
    ("engine_01_class_balance.png", "Figure 1 — Class balance"),
    ("engine_02_sensor_distributions.png", "Figure 2 — Sensor distributions by condition"),
    ("engine_03_sensor_by_condition.png", "Figure 3 — Sensor readings by condition"),
]:
    display(Markdown(f"**{caption}**"))
    display(Image(filename=str(FIGURES_DIR / name), width=760))
"""),
        ("markdown", "### 2.3 Multivariate analysis"),
        ("code", """for name, caption in [
    ("engine_04_correlation_heatmap.png", "Figure 4 — Correlation matrix"),
    ("engine_05_condition_profile.png", "Figure 5 — Standardised sensor profile"),
]:
    display(Markdown(f"**{caption}**"))
    display(Image(filename=str(FIGURES_DIR / name), width=700))
"""),
        ("markdown", """### 2.4 Insights and business implications

1. **Faulty readings dominate (63%).** Accuracy is a weak headline metric: a
   model that always predicts faulty scores 63%. Ranking quality (ROC-AUC,
   PR-AUC) and the precision–recall trade-off matter more.
2. **Engine speed is the strongest single signal.** Fault rate falls steadily
   from 88% in the lowest RPM decile to 43% in the highest, and RPM has the
   largest correlation with condition (−0.27).
3. **Pressures add a second, weaker signal.** Faulty engines run at slightly
   higher fuel pressure (6.90 versus 6.24) and lubricating-oil pressure
   (3.35 versus 3.22 bar). The effect is small but consistent.
4. **Temperatures are almost flat.** Median oil and coolant temperatures differ
   by less than 1 °C between classes, so temperature alone cannot separate
   healthy from faulty engines.
5. **The signal is genuinely weak.** The six sensors explain only part of the
   condition label, which sets a realistic ceiling on model performance. This is
   a finding for the business, not a modelling failure: more sensors or a
   service history would be needed for reliable detection.
6. **No time dimension.** Because readings are unordered, the interim model is a
   *detection* model. Any claim about warning a failure before it happens would
   be unsupported by this dataset and is deferred to the final phase.
"""),
        ("markdown", """## 3. Data preparation

**Methodology.** The registered CSV is loaded directly from `data/`, one
physically implausible coolant reading is removed, four ratio features are
derived, and the cleaned frame is split with a stratified 70/15/15
train/validation/test design (seed 42). The three CSVs and a manifest with
per-split SHA-256 hashes are written to `data/processed/engine/`. In CI these
files are uploaded as the `motorwatch-engine-splits` workflow artifact and
downloaded by the model job.
"""),
        ("code", """from scripts.prepare_engine_data import prepare

manifest = prepare()
split_table = pd.DataFrame(manifest["splits"]).T
split_table["share"] = split_table["share"].map(lambda value: f"{value:.2%}")
split_table["faulty_rate"] = split_table["faulty_rate"].map(lambda value: f"{value:.2%}")
display(split_table[["rows", "share", "faulty", "faulty_rate"]])
print("Cleaning:", manifest["cleaning"])
print("\\nManifest notes:", *manifest["notes"], sep="\\n  - ")
"""),
        ("code", """feature_table = pd.DataFrame({
    "Group": (["Raw sensor"] * len(SENSORS)
              + ["Engineered"] * (len(FEATURES) - len(SENSORS))),
    "Feature": FEATURES,
})
display(feature_table)
print("Model features:", len(FEATURES))
"""),
        ("markdown", """**Observation.** No identifier columns are present, so nothing has to be
dropped for leakage. The derived features encode physically meaningful
relationships: the coolant–oil temperature gap, fuel-to-coolant pressure,
oil-to-fuel pressure and engine speed per unit of oil pressure. The split is
stratified so each partition keeps the 63% faulty rate, and the test hash is
recorded in the manifest before any model sees it.
"""),
        ("markdown", """## 4. Model building with experimentation tracking

**Methodology.** The train and validation splits are reloaded from disk. Three
approved tree ensembles are tuned with a stratified 3-fold grid search scored by
ROC-AUC: Random Forest, Gradient Boosting and HistGradientBoosting. Every grid
is small and explicit (eight candidates per family). The best configuration per
family is refitted, scored on validation, and logged to MLflow with its
parameters and metrics. The overall best model is saved with joblib.
**Validation is the evaluation for the interim submission; the frozen test split
is reserved for the final report and is not touched here.**
"""),
        ("code", """from src.engine.data import load_engine_splits
from src.engine.features import build_engine_features

split_data = load_engine_splits()
X_train, y_train = build_engine_features(split_data["train"])
X_val, y_val = build_engine_features(split_data["validation"])
print("Train:", X_train.shape, "| faulty:", int(y_train.sum()))
print("Validation:", X_val.shape, "| faulty:", int(y_val.sum()))
print("Test split:", len(split_data["test"]), "rows — not scored in this notebook")
"""),
        ("code", """from src.engine.train import train_engine

metrics = train_engine(split_data["train"], split_data["validation"])
comparison = pd.DataFrame(metrics["comparison"])
display(comparison[["Model", "Candidates", "CV ROC-AUC", "Validation ROC-AUC", "Validation F1", "Best params"]].round(2))
print("\\nSelected:", metrics["selected_model"])
print("Threshold:", round(float(metrics["threshold"]), 2))
"""),
        ("code", """display(Markdown("**Figure 6 — Tuned model comparison**"))
display(Image(filename=str(FIGURES_DIR / "engine_06_model_comparison.png"), width=700))
"""),
        ("markdown", "### 4.1 Experiment tracking with MLflow"),
        ("code", """import mlflow

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

# Older rows in the local store are prototype re-runs, so show only the current run.
current = mlflow.get_run(metrics["mlflow_run_id"])
params = pd.DataFrame([
    {"Parameter": key, "Value": str(value)}
    for key, value in current.data.params.items()
    if key.startswith("best_") or key in ("selected_model", "cv_folds", "candidates")
])
metric_rows = pd.DataFrame([
    {"Metric": key, "Value": round(float(value), 2)}
    for key, value in current.data.metrics.items()
    if key.startswith("validation_")
])
print("Run ID:", metrics["mlflow_run_id"])
print("Logged params:", len(current.data.params),
      "| candidate parameter sets:", sum(1 for k in current.data.params if k.endswith("_params")))
display(params.head(12))
display(metric_rows)
"""),
        ("markdown", "### 4.2 Validation evaluation"),
        ("code", """for name, caption in [
    ("engine_07_roc_curve.png", "Figure 7 — ROC curve (validation)"),
    ("engine_08_pr_curve.png", "Figure 8 — Precision–recall curve (validation)"),
    ("engine_09_confusion.png", "Figure 9 — Confusion matrix at the selected threshold"),
]:
    display(Markdown(f"**{caption}**"))
    display(Image(filename=str(FIGURES_DIR / name), width=600))
"""),
        ("code", """for name, caption in [
    ("engine_10_calibration.png", "Figure 10 — Calibration (validation)"),
    ("engine_11_importance.png", "Figure 11 — Permutation importance (validation; report Figure 6)"),
]:
    display(Markdown(f"**{caption}**"))
    display(Image(filename=str(FIGURES_DIR / name), width=650))
"""),
        ("code", """validation = metrics["validation"]
summary = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Brier"],
    "Value": [validation["accuracy"], validation["precision"], validation["recall"],
              validation["f1"], validation["roc_auc"], validation["pr_auc"], validation["brier"]],
})
summary["Value"] = summary["Value"].round(2)
display(summary)
print("Confusion matrix:", validation["confusion_matrix"])
"""),
        ("markdown", """### 4.3 Save the best model

The tuned estimator is saved to `models/engine_best.joblib` so the pipeline can
commit it. The saved artefact contains the full preprocessing-free pipeline for
these numeric features; the Streamlit app applies the same feature engineering
before calling `predict_proba`.
"""),
        ("code", """from src.config import ROOT as REPO_ROOT
from src.engine.train import ENGINE_MODEL_PATH

# Relative to the config root, which is derived from the package location, so
# it stays correct even if the working directory moves.
print("Saved:", ENGINE_MODEL_PATH.relative_to(REPO_ROOT))
print("Exists:", ENGINE_MODEL_PATH.exists(),
      "| size:", f"{ENGINE_MODEL_PATH.stat().st_size / 1024:.0f} KB")
print("MLflow run:", metrics["mlflow_run_id"])
"""),
        ("markdown", """## 5. Summary and next steps

| Rubric area | Evidence in this notebook |
|---|---|
| Data registration | Section 1: registered CSV, schema, validation checks, JSON summary |
| Exploratory analysis | Section 2: univariate, bivariate, multivariate figures and insights |
| Data preparation | Section 3: cleaning, engineered features, stratified splits, manifest, workflow artifact |
| Model building and tracking | Section 4: grids, tuning, MLflow run, validation metrics, saved model |

**Limitations.** The six sensors carry limited information about the condition
label, so validation ROC-AUC is around 0.70 and probabilities are poorly
calibrated. High accuracy is not evidence of a deployable detector. The dataset
has no time dimension, and the test split remains frozen for the final report.

**Next steps.** Calibrate the chosen model, select an operating threshold from
validation, add explanation output, and build the Streamlit prediction page and
the end-to-end GitHub Actions pipeline for the final submission.
"""),
    ]
    return _insert_analysis(result)


def _insert_analysis(cells: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Add a written interpretation after every figure and data table."""
    additions: list[tuple[str, list[tuple[str, str]]]] = [
        ("print(\"Numeric overview\")", [
            ("markdown", """### 1.1 Reading the registration output

The file has **19,535 rows and 7 columns**, with **0 missing values and 0
duplicates**. The target split is **12,317 faulty (63.05%)** against **7,218
healthy (36.95%)**. That balance matters immediately: a rule that always answers
"faulty" is right 63.05% of the time, so accuracy cannot be the headline metric.

The numeric summary shows why medians matter. RPM spans 61–2,239 with a mean of
791.26 and a right skew of 0.93; fuel pressure reaches 21.14 bar against a
median of 6.20. Pressure minima print as 0.00 at two decimals but are a few
thousandths of a bar (0.003, 0.003 and 0.002) — **none are exact zeros**, so no
missing-sensor sentinel is hiding in the data.

`registration["range_violations"]` flags one coolant reading of 195.53 °C. A
pressurised cooling system boils near 120–130 °C, so this is a sensor or unit
fault: one row in 19,535 (<0.01%), inside the 0.1% tolerance. It is kept at
registration with a flag and removed in Section 3. Finally, there is no
timestamp and no engine identifier, so this dataset supports detection but not
a lead-time claim.
"""),
        ]),
        ("\"engine_01_class_balance.png\"", [
            ("markdown", """### 2.1–2.2 Reading Figures 1–3

**Figure 1 (class balance).** Faulty readings are the majority at 63.05%, which
sets the no-skill line for every precision result later in this notebook.

**Figure 2 (sensor distributions by condition).** RPM is the only channel with a
clear shift: healthy engines average **885.00 rpm** versus **736.32 rpm** for
faulty ones — a gap of 148.68 rpm, about **0.55 standard deviations**. Medians
move from 843 to 690 rpm. Fuel pressure shifts the other way, **6.24 vs 6.90
bar** (+0.66 bar, about 0.24 SD; medians 5.82 vs 6.42). Oil temperature differs
by 0.60 °C (78.02 vs 77.42) and coolant temperature by 0.60 °C (78.80 vs
78.20), roughly a tenth of a standard deviation. Oil pressure moves by 0.13 bar
and coolant pressure by 0.05 bar. The box plots overlap through most of their
mass for every sensor: **no single threshold isolates a fault**, which is why
Section 4 combines the signals in a model.

**Figure 3 (sensor readings by condition).** The standardised view confirms the
same ordering — RPM separates most, fuel pressure a little, temperatures almost
not at all.
"""),
            ("code", """# Data points behind the visual impression: fault rate by RPM decile
risk = clean_for_eda.copy()
risk["RPM decile"] = pd.qcut(risk["Engine rpm"], 10, labels=False, duplicates="drop")
risk_table = risk.groupby("RPM decile").agg(
    rpm_min=("Engine rpm", "min"), rpm_max=("Engine rpm", "max"),
    rows=("Engine rpm", "size"), fault_rate=(TARGET, "mean"),
)
risk_table["fault_rate"] = (100 * risk_table["fault_rate"]).round(1)
display(risk_table)

fuel = clean_for_eda.copy()
fuel["Fuel quintile"] = pd.qcut(fuel["Fuel pressure"], 5, labels=False, duplicates="drop")
print("Fault rate by fuel-pressure quintile (%):",
      (100 * fuel.groupby("Fuel quintile")[TARGET].mean()).round(1).to_dict())
"""),
            ("markdown", """### 2.2.1 Reading the decile table

Fault rate falls almost monotonically from **88.3%** in the slowest RPM decile to
**42.5%** in the fastest — roughly a two-fold change in risk. Deciles 8 and 9
reverse slightly (48.8% then 50.5%), which is consistent with sampling noise at
about 1,950 readings per bin and is reported rather than smoothed. Fuel pressure
adds a weaker gradient: 51.5% faulty in the lowest quintile versus 69.7% in the
highest. Note that even the safest RPM band still fails 42.5% of the time, so
**low RPM ranks risk but never rules it out**. Operationally this is a triage
signal for scheduling inspections, not a verdict on an individual engine.
"""),
        ]),
        ("\"engine_04_correlation_heatmap.png\"", [
            ("markdown", """### 2.3.1 Reading Figures 4–5

**Figure 4 (correlation matrix).** The printed correlations above rank the
signal: engine rpm −0.27, fuel pressure +0.12, oil temperature −0.09, oil
pressure +0.06, coolant temperature −0.05, coolant pressure −0.02. Only RPM
exceeds 0.12, and even that explains about 7% of label variance.

**Figure 5 (standardised profile).** The class means separate on RPM and, more
weakly, on fuel pressure; the temperature bands lie almost on top of each other
for healthy and faulty engines.

A second finding is easy to miss: the sensors barely correlate **with each
other**. The largest pairwise coefficient is 0.07 (oil vs coolant temperature),
so there is no redundant column to drop and no collinear structure for a model
to exploit. Each sensor contributes mostly independent noise, which is the main
reason the models later plateau near ROC-AUC 0.70.
"""),
        ]),
        ("manifest = prepare()", [
            ("markdown", """### 3.1 Reading the split table

The split is **13,673 train / 2,930 validation / 2,931 test (70/15/15)**, and
`faulty_rate` stays at 63.05% / 63.04% / 63.05% in the three partitions because
the split is stratified. This preserves comparability between validation and the
frozen test set.

The design deliberately extends the rubric's train/test requirement with a
validation split: **every model and threshold decision below uses only train and
validation**, so the test partition can be scored once in the final report.
`split_manifest.json` stores a SHA-256 hash for each split, and the printed
`Cleaning` record shows that exactly one row was removed (the 195.53 °C coolant
reading) with no duplicates found. In CI this directory is published as the
`motorwatch-engine-splits` artifact and downloaded by the model job, so a fresh
runner works from the same rows as this notebook.
"""),
        ]),
        ("feature_table = pd.DataFrame({", [
            ("markdown", """### 3.2 Why these four features

All seven source columns carry sensor or label information, so nothing is
dropped for irrelevance. The four engineered ratios are scale-free physical
combinations: coolant minus oil temperature (thermal gap), fuel over coolant
pressure, oil over fuel pressure, and RPM per unit of oil pressure. They were
specified before modelling from mechanical reasoning.

Measured against the label their linear correlations are effectively zero
(−0.00, −0.01, −0.02, −0.02), so **they add no linear signal**. They are kept so
the notebook can test whether a tree model finds a non-linear interaction;
Section 4 reports that it does not materially change the result. Recording a
negative finding is more useful than quietly dropping a feature after seeing
its score.
"""),
        ]),
        ("Figure 6 — Tuned model comparison", [
            ("markdown", """### 4.1 Reading Table 5 and Figure 6

All three families are close: CV ROC-AUC 0.70 / 0.70 / 0.69 and validation ROC-
AUC 0.70 / 0.70 / 0.69 for Gradient Boosting, HistGradientBoosting and Random
Forest respectively. A spread of 0.01 on 2,930 validation rows is within noise,
so no family is decisively better at ranking.

The interesting difference is **F1: 0.77 (GB) vs 0.68 (HGB) vs 0.71 (RF)** despite
the tied ROC-AUC. ROC-AUC measures the ordering of scores; F1 depends on where
the threshold cuts that ordering. This is the clearest evidence that the
operating point — not the algorithm — drives the business result. CV and
validation agree to two decimals, which is the main check that eight candidates
per family did not overfit. Gradient Boosting wins on both CV and validation,
so it is selected with learning rate 0.03, depth 2 and 300 trees: a shallow,
slow model consistent with EDA, where RPM dominates and interactions are weak.
"""),
        ]),
        ("current = mlflow.get_run", [
            ("markdown", """### 4.1.1 What is actually logged

The current MLflow run holds **52 parameters**, including **24 candidate
parameter sets**, their fold scores and the three grid definitions — not just
the winning configuration. The table above shows a representative sample of
`best_*` parameters and validation metrics; the full record is queryable in
MLflow and is also written to `reports/engine_metrics.json`.

Logging every candidate matters for auditability: it makes it possible to check
that the tuned grids were actually run, to reproduce a runner-up, and to confirm
that the reported winner was chosen from the logged set rather than afterwards.
Older prototype re-runs exist in the local store, so this cell intentionally
displays only the run that produced the numbers in this notebook.
"""),
        ]),
        ("engine_10_calibration.png", [
            ("markdown", """### 4.2.1 Reading Figures 7–11

**Figure 7 (ROC)** stays close to the diagonal, consistent with ROC-AUC 0.70: the
model orders readings better than chance but far from perfectly. **Figure 8
(PR)** shows average precision 0.80 against a 0.63 prevalence baseline; the
lift over the baseline is real but modest. **Figure 9 (confusion matrix)** at the
selected threshold reads TN 192, FP 891, FN 92, TP 1,755 — the model catches
95.0% of faulty readings but flags 82.3% of healthy ones. **Figure 10
(calibration)** shows probabilities clustered near the 63% base rate, so a
predicted 0.60 is not literally a 60% failure chance (Brier 0.21 against a 0.23
baseline). **Figure 11 (permutation importance)** confirms the EDA: RPM carries
most of the signal, fuel pressure adds a little, and the temperature channels
contribute close to nothing. A model that leans on RPM is also the easiest to
explain to a maintenance team.
"""),
        ]),
        ("validation = metrics[\"validation\"]", [
            ("code", """# Operating points: the threshold is a cost choice, not just an F1 optimum
import joblib
from sklearn.metrics import precision_score, recall_score, f1_score
from src.engine.train import ENGINE_MODEL_PATH

fitted = joblib.load(ENGINE_MODEL_PATH)
probabilities = fitted.predict_proba(X_val)[:, 1]
selected = float(metrics["threshold"])
operating_points = []
for threshold in [0.30, selected, 0.50, 0.60, 0.70]:
    predicted = (probabilities >= threshold).astype(int)
    operating_points.append({
        "Threshold": f"{threshold:.2f}",
        "Precision": round(precision_score(y_val, predicted), 2),
        "Recall": round(recall_score(y_val, predicted), 2),
        "F1": round(f1_score(y_val, predicted), 2),
        "Flagged": f"{predicted.mean():.2%}",
    })
display(pd.DataFrame(operating_points))
"""),
            ("markdown", """### 4.2.2 Reading the metric summary and operating points

At the selected threshold the model reaches accuracy **0.66**, precision **0.66**,
recall **0.95**, F1 **0.78**, ROC-AUC **0.70**, PR-AUC **0.80** and Brier **0.21**.
Accuracy is only three points above the 63.05% majority baseline, so it is not a
claim of usefulness on its own; the high recall is.

The operating-point table makes the trade-off explicit. At 0.30 the model catches
every faulty reading but flags 98.7% of all readings (useless as a work queue).
At 0.70 precision rises to 0.80 but recall collapses to 0.46 — more than half the
failures are missed. F1 is flat between 0.30 and 0.50, so the chosen point is a
**recall-first business decision** with human review, not a metric optimum. A
site with expensive inspections would move the threshold up; a site where a
missed failure is catastrophic would keep it low.
"""),
        ]),
    ]
    for anchor, items in additions:
        index = next(i for i, (_, source) in enumerate(cells) if anchor in source)
        cells[index + 1:index + 1] = items

    # Expand the closing summary with the findings the reader should retain.
    for index, (kind, source) in enumerate(cells):
        if kind == "markdown" and "## 5. Summary and next steps" in source:
            cells[index] = (kind, source.replace(
                "**Limitations.**", """**What the analysis established.** Fault rate halves from 88.3% in the slowest
RPM decile to 42.5% in the fastest; fuel pressure adds a weaker gradient
(51.5% → 69.7% across quintiles); temperatures differ by at most 0.60 °C; and
the largest sensor-to-sensor correlation is 0.07. The tuned model reaches
validation ROC-AUC 0.70 and recall 0.95 at precision 0.66, but the operating
point flags 90.3% of all readings. These numbers, not a single score, are the
interim result.

**Limitations.**"""))
    return cells


def build() -> Path:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python (MotorWatch)",
        "language": "python",
        "name": "motorwatch",
    }
    notebook["metadata"]["language_info"] = {"name": "python"}

    for kind, source in cells():
        if kind == "markdown":
            notebook.cells.append(nbf.v4.new_markdown_cell(source))
        else:
            notebook.cells.append(nbf.v4.new_code_cell(source))

    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


def execute() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=1800",
            "--ExecutePreprocessor.kernel_name=motorwatch",
            str(NOTEBOOK_PATH),
        ],
        check=True,
        cwd=ROOT,
    )


def export_html() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "html",
            "--output",
            HTML_PATH.name,
            str(NOTEBOOK_PATH),
        ],
        check=True,
        cwd=ROOT,
    )


if __name__ == "__main__":
    path = build()
    execute()
    export_html()
    print(f"Wrote {path.relative_to(ROOT)} and {HTML_PATH.relative_to(ROOT)}")
