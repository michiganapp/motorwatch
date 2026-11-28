# Running MotorWatch in GitHub Codespaces

Codespaces is a **cloud development environment**, not a hosting service. It is
useful for the viva/demo and for regenerating artefacts without a local setup,
but it does not replace a public app URL.

## Start a Codespace

1. Push this repository to GitHub (private is fine).
2. Open the repository → **Code** → **Codespaces** → **Create codespace on main**.
3. The devcontainer installs `requirements.txt` and registers the `motorwatch`
   Jupyter kernel automatically.

## Run the app

```bash
.venv/bin/streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

If the environment uses the devcontainer Python directly (no `.venv`), use:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Codespaces forwards port 8501 and offers an "Open in browser" link. The URL is
temporary and requires a GitHub session with access to the repository.

## Rebuild the interim artefacts

```bash
python scripts/register_data.py
python scripts/prepare_data.py
python scripts/tune_models.py
python scripts/build_interim_notebook.py
python scripts/build_report_pdf.py
```

`build_report_pdf.py` needs Google Chrome and is intended for a local machine;
in Codespaces, run the notebook export and skip the PDF step (or install Chrome
in the container).

## Important limitation

A Codespace stops after a period of inactivity, has a monthly usage quota, and
its forwarded URL is not a stable public address. For a reviewer-facing link,
use Streamlit Community Cloud (the current plan) or a small always-on VPS.
