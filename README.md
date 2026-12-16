# JARVIS X

A mobile-first Bengali/English personal AI assistant. This repository is being migrated from the legacy Streamlit app to a FastAPI + installable PWA architecture.

## Current status

- FastAPI backend scaffold: `backend/main.py`
- Mobile-first PWA interface: `web/`
- Browser speech recognition where supported
- Server-side AI provider integration; API keys are never placed in browser code
- Health endpoint: `GET /api/health`
- Chat endpoint: `POST /api/chat`

## Run locally

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Set OPENAI_API_KEY in .env (keep it secret)
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000.

## Environment

- `OPENAI_API_KEY`: required for AI replies; set only in the server environment.
- `OPENAI_MODEL`: optional, defaults to `gpt-4o-mini`.
- `CORS_ORIGINS`: comma-separated allowed origins. Set this to the production frontend origin before deployment.

## Important

This is the initial migration scaffold, not a completed production release. Persistent memory, streaming responses, file analysis, authenticated accounts, and native Android packaging still need implementation and testing. Never commit real API keys.
