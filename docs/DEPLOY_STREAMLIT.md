# Deploy MotorWatch to Streamlit Community Cloud

The repository is public at `https://github.com/michiganapp/motorwatch` and the
app entry point is `app.py` (the Predict page is `pages/1_Predict.py`).

## Steps

1. Go to **https://share.streamlit.io/** and sign in with GitHub as `michiganapp`.
2. Click **New app**.
3. Fill in:
   - **Repository:** `michiganapp/motorwatch`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings**:
   - Python version: **3.12**
   - Dependencies are taken from `requirements.txt` (already committed).
   - No secrets are required.
5. Click **Deploy**. The first build takes a few minutes.
6. Once the app is live, copy its URL (for example
   `https://michiganapp-motorwatch-app-xxxx.streamlit.app/`) and send it to me.

## What I will do with the URL

- Fill the **Deployed app** field on the final report cover.
- Rebuild the final PDF and copy it to the Drive submission folder.
- Open the deployed app, make a prediction with the six sensor inputs, and
  capture the required screenshot for **Output Evaluation**.

## Notes

- The app loads `models/engine_best.joblib` from the repository by a relative
  path; the model is committed on `main`.
- Codespaces is not used for hosting: its forwarded URL is temporary and
  access-controlled, so it cannot satisfy the rubric's "Community Cloud link +
  screenshot" criterion.
- Community Cloud apps sleep when idle; the Predict page works on open without
  any background worker.
