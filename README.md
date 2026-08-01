# Motor Insurance AI Agent

Agentic, fraud-aware motor insurance pricing and claims copilot. Streamlit front end backed by Google Gemini (gemini-2.5-flash) for natural-language explanations and Isolation Forest / Random Forest models for risk and fraud scoring.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # then paste your Gemini API key
```

## Run

```bash
streamlit run app.py
```

## Project layout

- `app.py` — Streamlit application entry point
- `backend/` — inference, risk engine, orchestrator, fusion modules
- `training/` — preprocessing and model training scripts
- `models/` — trained model artifacts (gitignored; requires Git LFS for large `.pkl` files)
- `datasets/` — raw data (gitignored)
- `prompts/` — prompt templates
- `tests/` — tests

> **Note:** `models/` and `datasets/` are not committed. Re-train via `training/` or restore them locally. The `.env` file holds your `GEMINI_API_KEY` and is never committed.
