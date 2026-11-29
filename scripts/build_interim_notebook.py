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
    return [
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
