"""Build the executed final notebook and export it to HTML.

The final notebook extends the interim notebook with the two sections that the
final rubric adds on top of it: the Streamlit deployment and the automated
GitHub Actions workflow. It reuses the interim cell definitions (registration,
EDA, preparation, tuning, MLflow), applies an editorial pass to the shared prose
so the final version reads naturally, then replaces the closing summary with
final-specific sections.

Run with:

    .venv/bin/python scripts/build_final_notebook.py

It writes ``notebooks/final/Rajeesh_Vengilatt_MotorWatch_Notebook.ipynb`` and,
after execution, the matching ``.html``. The interim notebook is not touched.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks" / "final"
NOTEBOOK_PATH = NOTEBOOK_DIR / "Rajeesh_Vengilatt_MotorWatch_Notebook.ipynb"
HTML_PATH = NOTEBOOK_DIR / "Rajeesh_Vengilatt_MotorWatch_Notebook.html"


def _interim_module():
    """Load the interim builder so both notebooks share one cell source."""
    spec = importlib.util.spec_from_file_location(
        "build_interim_notebook", ROOT / "scripts" / "build_interim_notebook.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


TITLE = """# MotorWatch — Final Project Notebook

**Learner:** Rajeesh Vengilatt
**Project:** MotorWatch — predictive maintenance on engine sensor data
**Scope:** registration → EDA → preparation → model building and tracking →
Streamlit deployment → GitHub Actions → final test results.

This notebook is the executed evidence behind the final report. Sections 0–4
take the registered dataset all the way to a saved, tuned model with an MLflow
record. Sections 5–7 cover the two final-only pieces — the Streamlit predictor
and the end-to-end workflow — and then read the frozen results from
`reports/engine_final_metrics.json`. The test split is **not** re-scored here, so
the one-look rule still holds.

**Dataset:** `engine_data.csv`, supplied with the capstone problem statement.
19,535 readings, six engine sensors and a binary `Engine Condition` field
(0 = healthy, 1 = faulty).

**Repository:** https://github.com/michiganapp/motorwatch
**Application:** https://motorwatch-4nfu79jnnwa3jtzdn8uv3h.streamlit.app

All figures below are generated from the registered CSV; no external images,
datasets or pre-trained models are used.

**Running elsewhere:** the notebook finds its own repository. On Google Colab
the first code cell clones the public repo and installs `mlflow`, so
*Runtime → Run all* reproduces every output below.
"""


# An editorial pass over the shared interim prose. These replace whole markdown
# cells, matched on their first line, so the interim builder stays untouched.
HUMANIZED = {
    "## 1. Data registration": """## 1. Data registration

The dataset lives in one place, `data/engine_data.csv`.
`scripts/register_engine_data.py` opens it, checks that all seven expected
columns are present, validates dtypes, the binary target, documented sensor
ranges and a plausible faulty rate, then prints a schema and summary. The same
summary is written to `reports/engine_data_registration.json` so later steps can
compare against it.
""",
    "### 1.1 Reading the registration output": """### 1.1 Reading the registration output

The file has **19,535 rows and 7 columns**, with **0 missing values and 0
duplicates**. The target splits **12,317 faulty (63.05%)** against **7,218
healthy (36.95%)**. That balance matters immediately: a rule that always answers
"faulty" is right 63.05% of the time, so accuracy cannot be the headline metric.

The numeric summary shows why medians matter. RPM spans 61–2,239 with a mean of
791.26 and a right skew of 0.93; fuel pressure reaches 21.14 bar against a
median of 6.20. Pressure minima print as 0.00 at two decimals but sit just below
0.01 bar — **none are exact zeros**, so no missing-sensor sentinel is hiding in
the data.

`registration["range_violations"]` flags one coolant reading of 195.53 °C. A
pressurised cooling system boils near 120–130 °C, so this is a sensor or unit
fault: one row in 19,535 (<0.01%), inside the 0.1% tolerance. It stays in the
registered file with a flag and is removed in Section 3. There is also no
timestamp and no engine identifier, so the data supports detection but not a
lead-time claim.
""",
    "## 2. Exploratory data analysis": """## 2. Exploratory data analysis

Univariate views describe each sensor on its own; bivariate views compare
sensors with the condition flag; multivariate views use a correlation matrix and
a standardised sensor profile per class. Every figure is generated from the
registered CSV and saved to `reports/figures/`.
""",
    "### 2.4 Insights and business implications": """### 2.4 Insights and business implications

1. **Faulty readings dominate (63%).** Accuracy is a weak headline: a model that
   always predicts faulty already scores 63%. Ranking quality and the
   precision–recall trade-off say more.
2. **Engine speed is the strongest single signal.** Fault rate falls from 88% in
   the lowest RPM decile to 43% in the highest, and RPM has the largest
   correlation with condition (−0.27).
3. **Pressures add a second, weaker signal.** Faulty engines run at slightly
   higher fuel pressure (6.90 versus 6.24) and lubricating-oil pressure (3.35
   versus 3.22 bar). The effect is small but consistent.
4. **Temperatures are almost flat.** Median oil and coolant temperatures differ
   by less than 1 °C between classes, so temperature alone cannot separate
   healthy from faulty engines.
5. **The signal is genuinely weak.** The six sensors explain only part of the
   label, which sets a realistic ceiling on model performance. That is a finding
   for the business, not a modelling failure: better detection needs more
   sensors or a service history.
6. **No time dimension.** Readings are unordered, so this is a detection model
   and the notebook makes no lead-time claim.
""",
    "## 3. Data preparation": """## 3. Data preparation

`scripts/prepare_engine_data.py` loads the registered CSV from `data/`, removes
one physically implausible coolant reading, derives four ratio features, and
splits the cleaned frame with a stratified 70/15/15 design (seed 42). The three
CSVs and a manifest of per-split SHA-256 hashes go to
`data/processed/engine/`. In CI those files travel to the model job as the
`motorwatch-engine-splits` artifact.
""",
    "## 4. Model building with experimentation tracking": """## 4. Model building with experimentation tracking

The train and validation splits are reloaded from disk. Three approved tree
ensembles — Random Forest, Gradient Boosting and HistGradientBoosting — are
tuned with a stratified 3-fold grid search scored by ROC-AUC, eight candidates
per family. The best configuration in each family is refitted, scored on
validation, and logged to MLflow with its parameters and metrics. The overall
winner is saved with joblib. Validation is the evaluation for this part; the
frozen test split is not touched here.
""",
    "### 4.3 Save the best model": """### 4.3 Save the best model

The tuned estimator is saved to `models/engine_best.joblib` so the pipeline can
commit it. The saved artefact is the full numeric pipeline; the Streamlit app
applies the same feature engineering before calling `predict_proba`.
""",
}


FINAL_SECTIONS = [
    ("markdown", """## 5. Model deployment (Streamlit)

The deployed predictor (`pages/1_Predict.py`) loads the model committed at
`models/engine_best.joblib`, collects the same six readings the dataset
provides, puts them in a single-row `pandas.DataFrame`, applies the identical
`add_engine_features` transformation used in training, and returns the predicted
class, probability and a plain-language recommendation. `requirements.txt` pins
every dependency so Streamlit Community Cloud can rebuild the environment.

The live app is at https://motorwatch-4nfu79jnnwa3jtzdn8uv3h.streamlit.app. The
cells below reproduce the app's core inference path, so the same logic can be
checked without opening the app.
"""),
    ("code", """import joblib

from src.config import ROOT as REPO_ROOT
from src.engine.features import add_engine_features
from src.engine.schema import FEATURES, TARGET_LABELS

# The app reads the committed model and the validation-chosen threshold.
model = joblib.load(REPO_ROOT / "models" / "engine_best.joblib")
stored = json.loads((REPO_ROOT / "reports" / "engine_metrics.json").read_text())
threshold = float(stored["threshold"])

# The same default reading as the Streamlit form: a single-row DataFrame.
reading = pd.DataFrame([
    {
        "Engine rpm": 746,
        "Lub oil pressure": 3.16,
        "Fuel pressure": 6.20,
        "Coolant pressure": 2.17,
        "lub oil temp": 76.82,
        "Coolant temp": 78.35,
    }
])
display(reading)

X_reading = add_engine_features(reading)[FEATURES]
probability = float(model.predict_proba(X_reading)[0, 1])
predicted = int(probability >= threshold)

print("Model:", stored["selected_model"])
print("Alert threshold:", f"{threshold:.2f}")
print("Predicted condition:", TARGET_LABELS[predicted])
print("Probability of fault:", f"{probability:.1%}")
print(
    "Recommendation:",
    "schedule an inspection" if predicted else "continue monitoring",
)
"""),
    ("code", """requirements = [
    line.strip()
    for line in (REPO_ROOT / "requirements.txt").read_text().splitlines()
    if line.strip() and not line.strip().startswith("#")
]
print("Pinned dependencies:", len(requirements))
display(pd.DataFrame({"requirement": requirements}))
"""),
    ("markdown", """**Observation.** The notebook and the app run the same path: load the
repository model, build a one-row DataFrame from the six readings, engineer the
four ratios, then compare `predict_proba` with the validation-chosen threshold
of 0.43. At the default reading the model returns a fault probability above the
threshold because the low RPM dominates the signal, which is what the EDA
suggested. The probability is a ranking score, not a calibrated failure chance,
so the app frames it as a prompt for inspection. The app is a decision aid, not
an autonomous controller.
"""),
    ("markdown", """## 6. Automated workflow (GitHub Actions)

`.github/workflows/pipeline.yml` sets `permissions: contents: write` and runs the
pipeline as two jobs. The `data` job installs, lints, tests, registers the
dataset, runs EDA, prepares the stratified splits and publishes them as the
`motorwatch-engine-splits` artifact. The `model` job downloads that artifact,
tunes, tracks and evaluates the model, uploads the model and metrics, then
commits the refreshed model bundle and build metadata back to `main` with
`[skip ci]` so the workflow cannot trigger itself. It runs on every push to
`main` and on `workflow_dispatch`. A `concurrency` group and
`git pull --rebase --autostash` keep competing write-backs from blocking each
other.
"""),
    ("code", """import yaml

workflow_path = REPO_ROOT / ".github" / "workflows" / "pipeline.yml"
workflow = yaml.safe_load(workflow_path.read_text())

# PyYAML reads the bare `on:` key as boolean True, so accept either form.
triggers = workflow.get("on") or workflow.get(True) or {}
print("Workflow:", workflow.get("name"))
print("Triggers:", list(triggers.keys()))
print("Permissions:", workflow.get("permissions"))

for job_name, job in workflow["jobs"].items():
    print(f"\\nJob: {job_name}")
    for step in job.get("steps", []):
        label = step.get("name") or step.get("uses") or step.get("run", "")[:60]
        print("  -", label)
"""),
    ("code", """reports = json.loads((REPO_ROOT / "reports" / "engine_metrics.json").read_text())
final = json.loads((REPO_ROOT / "reports" / "engine_final_metrics.json").read_text())
manifest = json.loads(
    (REPO_ROOT / "data" / "processed" / "engine" / "split_manifest.json").read_text()
)

print("Training run ID:", reports["mlflow_run_id"])
print("Artifact name: motorwatch-engine-splits")
print("Commit-back: enabled with contents: write and [skip ci]")
print("Frozen test hash:", final["test_split_sha256"][:20] + "…")
print("Manifest hash:  ", manifest["splits"]["test"]["sha256"][:20] + "…")
print("Hashes match:", final["test_split_sha256"] == manifest["splits"]["test"]["sha256"])
"""),
    ("markdown", """**Observation.** The workflow is the automation evidence for the rubric.
Every machine-learning step appears as a named YAML step, the splits cross the
job boundary as an artifact rather than through the filesystem, and the
write-back step commits the refreshed model bundle and build metadata to
`main`; the metrics travel as an artifact instead of a commit. The hash check
above shows that the test partition used for the final evaluation is the one
recorded at preparation time.
"""),
    ("markdown", """## 7. Final test results (scored once)

`scripts/evaluate_engine_final.py` checked the recorded test hash, fitted
isotonic calibration on validation only, chose the operating point on
validation, and scored the frozen test split **once**. Neither calibration nor
threshold fitting touched the test data. The numbers below are read from
`reports/engine_final_metrics.json`; nothing is re-scored in this notebook.
"""),
    ("markdown", """### 7.1 Evaluation code (read-only)

The frozen split was scored once by `scripts/evaluate_engine_final.py`. The
script is printed below for verification; this cell only reads and displays it,
so the one-look rule is not broken.
"""),
    ("code", """from pathlib import Path

eval_path = REPO_ROOT / "scripts" / "evaluate_engine_final.py"
print(eval_path.read_text())
"""),
    ("code", """raw = final["raw_model"]["metrics"]
calibrated = final["calibrated_model"]

results = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Brier"],
    "Raw model": [raw["accuracy"], raw["precision"], raw["recall"], raw["f1"],
                  raw["roc_auc"], raw["pr_auc"], raw["brier"]],
    "Calibrated": [calibrated["accuracy"], calibrated["precision"], calibrated["recall"],
                   calibrated["f1"], calibrated["roc_auc"], calibrated["pr_auc"],
                   calibrated["brier"]],
})
display(results.round(2))

print("Test rows:", final["rows"]["test"], "| threshold:", f"{raw['threshold']:.2f}")
print("Confusion matrix:", raw["confusion_matrix"])
print("Faulty readings caught:", raw["confusion_matrix"]["tp"],
      "of", raw["support"]["faulty"])
"""),
    ("markdown", """### 7.2 Reading the final results

On the frozen test split the raw model reaches **ROC-AUC 0.70**, **PR-AUC
0.80**, **accuracy 0.66**, **precision 0.66**, **recall 0.94** and **F1 0.78**.
It catches **1,745 of 1,848 faulty readings** but flags **901 of 1,083 healthy
ones**. That is the operating point we wanted: a recall-first triage queue with
human review, not an autonomous shut-off. Isotonic calibration leaves Brier at
**0.21** (0.2073 versus 0.2068 raw) against a 0.23 prevalence baseline, so the
simpler raw model is reported. Validation and test scores agree to about 0.01,
which is the main evidence that the split did not leak.
"""),
    ("markdown", """## 8. Summary, limitations and submission evidence

| Rubric area | Evidence in this notebook |
|---|---|
| Data registration | Section 1: registered CSV, schema, validation checks, JSON summary |
| Exploratory analysis | Section 2: univariate, bivariate, multivariate figures and insights |
| Data preparation | Section 3: cleaning, engineered features, stratified splits, manifest, workflow artifact |
| Model building and tracking | Section 4: 24 candidate grids, MLflow run, validation metrics, saved model |
| Model deployment | Section 5: committed model, one-row DataFrame input, engineered features, prediction |
| GitHub Actions | Section 6: `pipeline.yml` steps, artifact hand-off, commit-back, triggers |
| Output evaluation | Sections 6–7: workflow configuration and frozen test results |
| Actionable insights | Sections 2.4, 4.2.2 and 7.2: recall-first operating point and business implications |

**What the analysis established.** Fault rate halves from 88.3% in the slowest
RPM decile to 42.5% in the fastest; fuel pressure adds a weaker gradient
(51.5% → 69.7% across quintiles); temperatures differ by at most 0.60 °C; and
the largest sensor-to-sensor correlation is 0.07. The tuned Gradient Boosting
model reaches validation ROC-AUC 0.70 and test ROC-AUC 0.70, with recall 0.94 at
precision 0.66. The operating point flags about 90% of all readings, so the
business use is a prioritised inspection queue, not a verdict.

**Limitations.** The six sensors carry limited information about the condition
label, so ranking quality plateaus near ROC-AUC 0.70 and probabilities are
poorly calibrated. There is no time dimension and no engine identifier, so this
is a detection model, not a failure-prediction model with lead time. The test
split was scored once and must not be reused for further tuning.

**Next steps.** Collect service history and time-stamped readings to support a
lead-time claim; add cost-sensitive threshold selection once inspection and
missed-failure costs are known; monitor calibration drift in production.

**Submission evidence.** Final report:
`Rajeesh_Vengilatt_MotorWatch_FinalReport.pdf`. Repository:
https://github.com/michiganapp/motorwatch. Application:
https://motorwatch-4nfu79jnnwa3jtzdn8uv3h.streamlit.app.
"""),
]


def cells() -> list[tuple[str, str]]:
    interim = _interim_module()
    result = interim.cells()

    # Retitle and rescope the opening cell.
    result[0] = ("markdown", TITLE)

    # Editorial pass over shared prose, matched on the first line.
    for index, (kind, source) in enumerate(result):
        if kind != "markdown":
            continue
        for prefix, replacement in HUMANIZED.items():
            if source.startswith(prefix):
                result[index] = ("markdown", replacement)
                break

    # Replace the interim closing summary with the final sections.
    for index, (kind, source) in enumerate(result):
        if kind == "markdown" and source.startswith("## 5. Summary and next steps"):
            result[index : index + 1] = FINAL_SECTIONS
            break
    else:  # pragma: no cover - guards against a renamed interim section
        raise RuntimeError("Interim closing summary not found")

    return result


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
            "--ExecutePreprocessor.timeout=2400",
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
