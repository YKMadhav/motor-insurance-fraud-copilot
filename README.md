# Motor Insurance Fraud Copilot

A Streamlit application for assessing motor-insurance claim fraud risk. It uses an Isolation Forest model to produce a fraud-risk index, then generates claim, coverage, premium, and review recommendations. An optional Gemini integration answers questions about a completed analysis.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

cp .env.example .env   # Optional: add a Gemini API key for the chat feature
```

## Run

```bash
streamlit run app.py
```

The analysis interface runs without a Gemini key; only the chat copilot requires `GEMINI_API_KEY`.

## Model and data artifacts

The app loads its inference artifacts from `models/`. Those files, along with source datasets in `datasets/`, are intentionally ignored by Git because they can be large and may contain sensitive data. Restore the approved artifacts locally before using live inference; otherwise the app starts in demo mode.

The local model artifacts were generated with different scikit-learn releases. Use the release that produced an artifact or retrain it in your environment before relying on live results; scikit-learn warns when a serialized model is opened with a different version.

## Project layout

- `app.py` — Streamlit application entry point
- `backend/` — reusable Random Forest inference and risk-scoring modules
- `training/` — preprocessing and Random Forest training scripts
- `models/` — local trained-model artifacts (Git-ignored)
- `datasets/` — raw data (gitignored)
- `prompts/` — prompt templates

> **Note:** The Streamlit interface uses the root-level Isolation Forest artifacts. The reusable modules in `backend/` use the separate `fraud_oracle/` and `car_insurance/` Random Forest artifacts produced by the training scripts.
