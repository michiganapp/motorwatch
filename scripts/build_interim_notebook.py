"""Build the executed interim notebook and export it to HTML.

The notebook is generated from source strings so it stays in version control as
plain, reviewable Python.  Run this script to (re)build and execute it:

    .venv/bin/python scripts/build_interim_notebook.py

It writes ``notebooks/MotorWatch_Interim.ipynb`` and, after execution,
``notebooks/MotorWatch_Interim.html``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_PATH = NOTEBOOK_DIR / "MotorWatch_Interim.ipynb"
HTML_PATH = NOTEBOOK_DIR / "MotorWatch_Interim.html"


def cells() -> list[tuple[str, str]]:
    return [
        ("markdown", """# MotorWatch — Interim Project Notebook

**Learner:** Raj
**Project:** MotorWatch — predictive maintenance on the AI4I 2020 dataset
**Scope:** data registration → exploratory analysis → data preparation →
model building with experimentation tracking.

This notebook is the executed evidence for the interim report. It reads the
registered dataset from `data/`, writes the train/validation/test splits, tunes
three tree ensembles, logs every tuned parameter and metric to MLflow, and saves
the best model. The frozen test split is **not** scored here; test evaluation is
reserved for the final report.

**Dataset source:** AI4I 2020 Predictive Maintenance Dataset, UCI Machine
Learning Repository (Matzka, 2020), CC BY 4.0 — `data/ai4i2020.csv`.
"""),
        ("markdown", "## 0. Setup"),
        ("code", """from pathlib import Path
import json
import os
import sys

ROOT = Path.cwd()
if not (ROOT / "src").exists() and (ROOT.parent / "src").exists():
    os.chdir(ROOT.parent)
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib
%matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display

from src.config import (
    DATASET_PATH,
    FAILURE_MODES,
    FIGURES_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    RAW_SENSOR_FEATURES,
    TARGET,
    TUNED_MODEL_PATH,
)

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 140)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
print("Working directory:", ROOT)
print("pandas", pd.__version__, "| matplotlib", matplotlib.__version__)
"""),
        ("markdown", """## 1. Data registration

**Methodology.** The dataset is stored once in the repository at
`data/ai4i2020.csv`. `scripts/register_data.py` loads it, checks that all 14
expected columns are present, validates dtypes, binary flags, machine types,
sensor ranges and failure prevalence, then prints a schema and summary. The
same summary is written to `reports/data_registration.json`.
"""),
        ("code", """from scripts.register_data import register

registration = register()
frame = pd.read_csv(DATASET_PATH)
frame.columns = [c.replace("\\ufeff", "").strip() for c in frame.columns]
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
display(frame[RAW_SENSOR_FEATURES].describe().round(2))
print("Failure counts:", frame[TARGET].value_counts().to_dict())
"""),
        ("markdown", """### Registration checks

| Check | Result |
|---|---|
| Dataset present at `data/ai4i2020.csv` | Pass |
| All 14 expected columns | Pass |
| No null values | Pass |
| Target and failure-mode flags binary | Pass |
| Machine types in L / M / H | Pass |
| Sensor values inside documented ranges | Pass |
| Failure prevalence plausible (0–20%) | Pass |

**Observation.** The file contains 10,000 readings, 339 failures (3.39%) and no
missing values. There is no timestamp and every Product ID is unique, so the
data cannot support a time-based split or a lead-time claim. This constrains the
choice of validation design, discussed in the report.
"""),
        ("markdown", """## 2. Exploratory data analysis

**Methodology.** Univariate views describe each variable on its own; bivariate
views compare sensors with the failure flag and with machine type; multivariate
views use a correlation matrix and standardised sensor profiles per failure
mode. All figures are generated from the registered CSV and saved to
`reports/figures/`.
"""),
        ("markdown", "### 2.1 Univariate analysis"),
        ("code", """counts = frame[TARGET].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(["Healthy", "Failure"], counts.values, color=["#22c55e", "#ef4444"])
for bar, value in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 80,
            f"{value:,} ({value / len(frame):.2%})", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Readings")
ax.set_title("Figure 1 — Class balance")
ax.set_ylim(0, counts.max() * 1.18)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "01_class_balance.png", dpi=200)
plt.show()
"""),
        ("code", """fig, axes = plt.subplots(2, 3, figsize=(14, 7))
axes = axes.ravel()
for ax, column in zip(axes, RAW_SENSOR_FEATURES):
    sns.histplot(data=frame, x=column, hue=TARGET, bins=40, stat="density",
                 common_norm=False, palette={0: "#22c55e", 1: "#ef4444"},
                 alpha=0.55, ax=ax, legend=False)
    ax.set_title(column, fontsize=10)
    ax.set_xlabel("")
axes[-1].axis("off")
fig.suptitle("Figure 2 — Sensor distributions by failure status", fontsize=13)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "02_sensor_distributions.png", dpi=200)
plt.show()
"""),
        ("markdown", "### 2.2 Bivariate analysis"),
        ("code", """fig, axes = plt.subplots(2, 3, figsize=(14, 7))
axes = axes.ravel()
for ax, column in zip(axes, RAW_SENSOR_FEATURES):
    sns.boxplot(data=frame, x=TARGET, y=column, hue=TARGET,
                palette={0: "#22c55e", 1: "#ef4444"}, legend=False,
                showfliers=False, ax=ax)
    ax.set_xticks([0, 1], ["Healthy", "Failure"])
    ax.set_xlabel("")
    ax.set_title(column, fontsize=10)
axes[-1].axis("off")
fig.suptitle("Figure 3 — Sensor readings by failure status", fontsize=13)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "17_sensor_by_failure.png", dpi=200)
plt.show()
"""),
        ("code", """rate = frame.groupby("Type", observed=True)[TARGET].agg(["mean", "count"]).reindex(["L", "M", "H"])
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(rate.index, rate["mean"] * 100, color="#6366f1")
for bar, (_, row) in zip(bars, rate.iterrows()):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.12,
            f"{row['mean']:.2%}\\n(n={int(row['count']):,})", ha="center", fontsize=9)
ax.set_xlabel("Machine type")
ax.set_ylabel("Failure rate (%)")
ax.set_title("Figure 4 — Failure rate by machine type")
ax.set_ylim(0, rate["mean"].max() * 100 * 1.3)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "18_failure_rate_by_type.png", dpi=200)
plt.show()
display(rate.round(4))
"""),
        ("markdown", "### 2.3 Multivariate analysis"),
        ("code", """corr_columns = [*RAW_SENSOR_FEATURES, TARGET, *FAILURE_MODES]
corr = frame[corr_columns].corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True,
            cbar_kws={"shrink": 0.75}, ax=ax)
ax.set_title("Figure 5 — Correlation matrix of sensors, target and failure modes")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "03_correlation_heatmap.png", dpi=200)
plt.show()
"""),
        ("code", """z = (frame[RAW_SENSOR_FEATURES] - frame[RAW_SENSOR_FEATURES].mean()) / frame[RAW_SENSOR_FEATURES].std()
profile = pd.DataFrame({mode: z[frame[mode].astype(bool)].mean()
                        for mode in FAILURE_MODES if frame[mode].any()})
fig, ax = plt.subplots(figsize=(8, 5))
sns.heatmap(profile, annot=True, fmt=".2f", cmap="vlag", center=0,
            cbar_kws={"label": "mean z-score vs fleet", "shrink": 0.8}, ax=ax)
ax.set_title("Figure 6 — Standardised sensor profile by failure mode")
ax.set_xlabel("Failure mode")
ax.set_ylabel("")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "19_sensor_profile_by_mode.png", dpi=200)
plt.show()
display(profile.round(2))
"""),
        ("markdown", """### 2.4 Insights and business implications

1. **Failure is rare (3.39%).** Accuracy is a misleading headline metric: a model
   that always predicts healthy scores 96.6%. Ranking quality (PR-AUC) and recall
   at a usable precision matter more.
2. **Tool wear and torque separate failures most strongly.** The boxplots and
   correlation matrix show wear, torque and their product moving with the
   failure flag. These are also the quantities behind the dataset's rule-generated
   failure modes, so the model is learning the physics of the generator.
3. **Process–air temperature difference carries signal.** HDF failures show a
   compressed temperature difference, visible in the per-mode profile.
4. **Machine type is not a simple risk ranking.** The L type has the highest
   failure rate in this sample (3.9%), followed by M (2.8%) and H (2.1%). Type is
   therefore a useful control variable, but the business should not assume that
   the heavier machine is automatically the riskiest.
5. **No time dimension.** Because readings are unordered, the interim model is a
   *detection* model. Any claim about warning a failure before it happens would
   be unsupported by this dataset and is deferred to a documented simulator in
   the final phase.
"""),
        ("markdown", """## 3. Data preparation

**Methodology.** The registered CSV is loaded directly from `data/`, identifiers
that carry no sensor signal are removed, and the cleaned frame is split with a
stratified 70/15/15 train/validation/test design (seed 42). The three CSVs and a
manifest with per-split SHA-256 hashes are written to `data/processed/`. In CI
these files are uploaded as the `motorwatch-splits` workflow artifact and
downloaded by the model job.
"""),
        ("code", """from src.data.load import save_splits
from src.data.split import assert_disjoint, make_splits, split_manifest

DROP_COLUMNS = ["Product ID"]
clean = frame.drop(columns=DROP_COLUMNS)
print("Dropped:", DROP_COLUMNS, "| remaining columns:", clean.shape[1])

splits = make_splits(clean)
assert_disjoint(splits)
manifest = split_manifest(splits)
save_splits(splits, manifest)

split_table = pd.DataFrame(manifest["splits"]).T
display(split_table[["rows", "share", "failure_count", "failure_rate"]])
print("\\nManifest notes:", *manifest["notes"], sep="\\n  - ")
"""),
        ("code", """from src.config import DETECTION_FEATURES, ENGINEERED_FEATURES, TYPE_FEATURES

feature_table = pd.DataFrame({
    "Group": (["Raw sensor"] * len(RAW_SENSOR_FEATURES)
              + ["Engineered"] * len(ENGINEERED_FEATURES)
              + ["Machine type"] * len(TYPE_FEATURES)),
    "Feature": [*RAW_SENSOR_FEATURES, *ENGINEERED_FEATURES, *TYPE_FEATURES],
})
display(feature_table)
print("Model features:", len(DETECTION_FEATURES))
"""),
        ("markdown", """**Observation.** Dropping `Product ID` removes a unique label that could leak
identity without adding signal. `UDI` is retained only as the row key used by the
split manifest's frozen-test hash; it is not a model feature. The derived
features encode the physical quantities in the generator: temperature difference,
mechanical power, wear–torque load, rpm–torque load and a normalised wear ratio.
"""),
        ("markdown", """## 4. Model building with experimentation tracking

**Methodology.** The train and validation splits are reloaded from the workflow
artifact on disk. Three approved tree ensembles are tuned with a stratified
3-fold grid search scored by PR-AUC: Random Forest, Gradient Boosting and
HistGradientBoosting. Every grid is small and explicit. The best configuration
per family is refitted, scored on validation, and logged to MLflow with its
parameters and metrics. The overall best model is saved with joblib.
"""),
        ("code", """from src.data.load import load_splits
from src.features.engineering import build_detection_features

split_data = load_splits()
X_train, y_train = build_detection_features(split_data["train"])
X_val, y_val = build_detection_features(split_data["validation"])
print("Train:", X_train.shape, "| positives:", int(y_train.sum()))
print("Validation:", X_val.shape, "| positives:", int(y_val.sum()))
print("Test split:", len(split_data["test"]), "rows — not scored in this notebook")
"""),
        ("code", """from src.models.tuning import select_best, tune_models, tuned_frame, validation_metrics

results = tune_models(X_train, y_train)
validation = {r.name: validation_metrics(r.estimator, X_val, y_val) for r in results}
comparison = tuned_frame(results, validation)
display(comparison)

print("\\nTuned parameters")
for result in results:
    print(f"  {result.name:22s} {result.best_params}")
"""),
        ("code", """fig, ax = plt.subplots(figsize=(8, 4))
positions = np.arange(len(comparison))
ax.bar(positions - 0.18, comparison["CV PR-AUC"], width=0.36, label="CV PR-AUC", color="#6366f1")
ax.bar(positions + 0.18, comparison["Validation PR-AUC"], width=0.36, label="Validation PR-AUC", color="#f59e0b")
ax.set_xticks(positions, comparison["Model"], rotation=10)
ax.set_ylim(0.80, 0.96)
ax.set_ylabel("PR-AUC")
ax.set_title("Figure 7 — Tuned model comparison")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "20_tuning_comparison.png", dpi=200)
plt.show()
"""),
        ("markdown", "### 4.1 Experiment tracking with MLflow"),
        ("code", """import mlflow

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

best = select_best(results, validation)
with mlflow.start_run(run_name="interim-notebook-tuning") as run:
    mlflow.set_tags({"stage": "interim", "rubric": "experimentation-tracking"})
    mlflow.log_params({f"best_{key}": value for key, value in best.best_params.items()})
    mlflow.log_params({
        "selected_model": best.name,
        "cv_folds": 3,
        "candidates_evaluated": int(comparison["Candidates"].sum()),
        "features": X_train.shape[1],
    })
    for result in results:
        prefix = result.name.lower().replace(" ", "_")
        mlflow.log_metrics({
            f"{prefix}_cv_pr_auc": result.cv_pr_auc,
            f"{prefix}_validation_pr_auc": validation[result.name]["pr_auc"],
            f"{prefix}_validation_brier": validation[result.name]["brier"],
        })
    mlflow.log_metrics({
        "best_validation_pr_auc": validation[best.name]["pr_auc"],
        "best_validation_roc_auc": validation[best.name]["roc_auc"],
        "best_validation_brier": validation[best.name]["brier"],
    })
    run_id = run.info.run_id

print("Selected:", best.name)
print("Run ID  :", run_id)
print("Params  :", best.best_params)

runs = mlflow.search_runs(experiment_names=[MLFLOW_EXPERIMENT], max_results=10)
cols = [c for c in runs.columns if c.startswith(("tags.mlflow.runName", "params.best_", "metrics.best_"))]
display(runs[cols].head(8))
"""),
        ("markdown", "### 4.2 Validation evaluation"),
        ("code", """import joblib
from sklearn.calibration import calibration_curve
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             brier_score_loss, precision_recall_curve)
from sklearn.inspection import permutation_importance

model = best.estimator
prob = model.predict_proba(X_val)[:, 1]
precision, recall, _ = precision_recall_curve(y_val, prob)
ap = average_precision_score(y_val, prob)
brier = brier_score_loss(y_val, prob)

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(recall, precision, color="#6366f1", label=f"PR curve (AP = {ap:.4f})")
ax.axhline(y_val.mean(), color="grey", linestyle="--", label=f"Prevalence = {y_val.mean():.3f}")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Figure 8 — Precision–recall curve (validation)")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "21_tuned_pr_curve.png", dpi=200)
plt.show()
print(f"Validation PR-AUC {ap:.4f} | Brier {brier:.4f}")
"""),
        ("code", """predicted = (prob >= 0.5).astype(int)
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(y_val, predicted, display_labels=["Healthy", "Failure"],
                                        cmap="Blues", colorbar=False, ax=ax)
ax.set_title("Figure 9 — Confusion matrix at 0.5")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "22_tuned_confusion.png", dpi=200)
plt.show()
"""),
        ("code", """fraction, mean_predicted = calibration_curve(y_val, prob, n_bins=10, strategy="quantile")
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
ax.plot(mean_predicted, fraction, marker="o", color="#ef4444", label=f"Model (Brier {brier:.4f})")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed failure rate")
ax.set_title("Figure 10 — Calibration on validation")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "23_tuned_calibration.png", dpi=200)
plt.show()
"""),
        ("code", """importance = permutation_importance(model, X_val, y_val, scoring="average_precision",
                                   n_repeats=5, random_state=42, n_jobs=-1)
order = np.argsort(importance.importances_mean)
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(np.array(DETECTION_FEATURES)[order], importance.importances_mean[order], color="#10b981")
ax.set_xlabel("Mean PR-AUC drop when permuted")
ax.set_title("Figure 11 — Permutation importance (validation)")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "24_tuned_importance.png", dpi=200)
plt.show()
"""),
        ("markdown", """### 4.3 Save the best model

The tuned estimator is saved to `models/detection_tuned.joblib` so the pipeline
can commit it. The production artefact `models/detection_calibrated.joblib`
adds isotonic calibration and a validation-chosen operating threshold on top of
the same model family; both are reported in the interim report.
"""),
        ("code", """joblib.dump(model, TUNED_MODEL_PATH)
print("Saved:", TUNED_MODEL_PATH.relative_to(ROOT))
print("Exists:", TUNED_MODEL_PATH.exists(), "| size:", f"{TUNED_MODEL_PATH.stat().st_size / 1024:.0f} KB")
"""),
        ("markdown", """## 5. Summary and next steps

| Rubric area | Evidence in this notebook |
|---|---|
| Data registration | Section 1: registered CSV, schema, validation checks, JSON summary |
| Exploratory analysis | Section 2: univariate, bivariate, multivariate figures and insights |
| Data preparation | Section 3: cleaning, stratified splits, manifest, workflow artifact |
| Model building and tracking | Section 4: grids, tuning, MLflow run, validation metrics, saved model |

**Limitations.** The dataset's labels are generated from deterministic rules on
the same sensors, so high PR-AUC is expected and does not prove field
performance. There is one dataset and no time dimension. The test split remains
frozen for the final report.

**Next steps.** Calibrate the chosen model, select an operating threshold from
validation, add SHAP explanations, and — because AI4I cannot support lead-time
claims — build the documented simulator used for the Tier 2 early-warning
evaluation in the final phase.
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
            "--ExecutePreprocessor.timeout=1200",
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
