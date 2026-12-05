"""Build the executed final notebook and export it to HTML.

The final notebook extends the interim notebook with the two sections that the
final rubric adds on top of it: the Streamlit deployment and the automated
GitHub Actions workflow. It reuses the interim cell definitions (registration,
EDA, preparation, tuning, MLflow) so both notebooks cannot drift apart, then
replaces the closing summary with final-specific sections.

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
**Scope:** data registration → exploratory analysis → data preparation →
model building with experimentation tracking → Streamlit deployment →
automated GitHub Actions workflow → final test evaluation.

This notebook is the executed evidence for the final report. Sections 0–4
reproduce the pipeline from the registered dataset: validation, stratified
splits, three tuned tree ensembles, MLflow tracking and a saved model. Sections
5–7 demonstrate the two parts the final rubric adds — the Streamlit predictor
and the end-to-end workflow — and read the frozen test results that were scored
once in `reports/engine_final_metrics.json`. **The test split is not re-scored
here**, so the one-look rule holds.

**Dataset:** `engine_data.csv`, supplied with the capstone problem statement.
19,535 readings, six engine sensors and a binary `Engine Condition`
(0 = healthy, 1 = faulty).

**Repository:** https://github.com/michiganapp/motorwatch
**Application:** https://motorwatch-4nfu79jnnwa3jtzdn8uv3h.streamlit.app

**Running elsewhere:** the notebook is self-locating. On Google Colab the first
code cell clones the public repository and installs the one extra package
(`mlflow`), so *Runtime → Run all* reproduces every output below.
"""


FINAL_SECTIONS = [
    ("markdown", """## 5. Model deployment (Streamlit)

**Methodology.** The deployed predictor (`pages/1_Predict.py`) loads the model
committed at `models/engine_best.joblib`, collects the same six sensor readings
the dataset provides, stores them in a single-row `pandas.DataFrame`, applies
the identical `add_engine_features` transformation used in training, and shows
the predicted class, the probability and a plain-language recommendation.
`requirements.txt` pins every dependency so Streamlit Community Cloud can rebuild
the environment.

The live app is at https://motorwatch-4nfu79jnnwa3jtzdn8uv3h.streamlit.app.
This section reproduces the app's core inference path in the notebook, so the
same logic can be inspected without opening the app.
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
    ("markdown", """**Observation.** The notebook and the Streamlit app run the same inference
path: load the repository model, build a one-row DataFrame from the six
readings, engineer the four ratios, then compare `predict_proba` with the
validation-chosen threshold of 0.43. At the default reading the model returns a
fault probability above the threshold because the low RPM dominates the signal,
which is consistent with the EDA. The probability is a ranking score, not a
calibrated failure chance, so the app presents it as a prompt for inspection.
The app is a decision aid, not an autonomous controller.
"""),
    ("markdown", """## 6. Automated workflow (GitHub Actions)

**Methodology.** `.github/workflows/pipeline.yml` declares
`permissions: contents: write` and runs the pipeline in order: install, validate
the dataset, prepare the stratified splits, upload them as the
`motorwatch-engine-splits` artifact, download that artifact in the model job,
tune and log to MLflow, evaluate, upload the model/metrics/figures, and commit
the updated artefacts back to `main` with `[skip ci]` so the workflow cannot
trigger itself. A `concurrency` group and `git pull --rebase --autostash`
prevent competing write-backs from blocking each other.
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
    ("markdown", """**Observation.** The workflow is the automation evidence for the rubric: every
machine-learning step is a named YAML step, the splits cross the job boundary as
an artifact rather than through the filesystem, and the write-back step commits
the refreshed model, metrics and figures to `main`. The hash check above proves
the test partition used for the final evaluation is the one recorded at
preparation time.
"""),
    ("markdown", """## 7. Final test results (scored once)

**Methodology.** `scripts/evaluate_engine_final.py` verified the recorded test
hash, fitted isotonic calibration on validation only, chose the operating point
on validation and scored the frozen test split **once**. Calibration and
threshold fitting never touched the test split. The numbers below are read from
`reports/engine_final_metrics.json`; this notebook does not re-score anything.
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
    ("markdown", """### 7.1 Reading the final results

On the frozen test split the raw model reaches **ROC-AUC 0.70**, **PR-AUC
0.80**, **accuracy 0.66**, **precision 0.66**, **recall 0.94** and **F1 0.78**.
It catches **1,745 of 1,848 faulty readings** but flags **901 of 1,083 healthy
ones**. That is the intended operating point: a recall-first triage queue with
human review, not an autonomous shut-off. Isotonic calibration leaves the Brier
score at **0.21** (0.2073 versus 0.2068 raw) against a 0.23 prevalence baseline,
so the simpler raw model is reported. Validation and test scores agree to within
about 0.01, which is the main evidence that the split did not leak.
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
| Output evaluation | Sections 6–7: green workflow evidence and frozen test results |
| Actionable insights | Sections 2.4, 4.2.2 and 7.1: recall-first operating point and business implications |

**What the analysis established.** Fault rate halves from 88.3% in the slowest
RPM decile to 42.5% in the fastest; fuel pressure adds a weaker gradient
(51.5% → 69.7% across quintiles); temperatures differ by at most 0.60 °C; and
the largest sensor-to-sensor correlation is 0.07. The tuned Gradient Boosting
model reaches validation ROC-AUC 0.70 and test ROC-AUC 0.70, with recall 0.94 at
precision 0.66. The operating point flags about 90% of all readings, so the
business use is a prioritised inspection queue, not a verdict.

**Limitations.** The six sensors carry limited information about the condition
label, so ranking quality plateaus near ROC-AUC 0.70 and probabilities are
poorly calibrated. The dataset has no time dimension and no engine identifier,
so this is a detection model, not a failure-prediction model with lead time.
The test split was scored once and must not be re-used for further tuning.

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
