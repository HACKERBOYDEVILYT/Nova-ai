# JARVIS X

A mobile-first Bengali/English personal AI assistant with a FastAPI backend and installable web app (PWA).

## Features currently present
- FastAPI health and chat endpoints
- Gemini streaming as the primary AI provider
- Optional OpenAI-compatible One AI provider
- Server-side API key handling (never expose keys in browser code)
- Browser speech-to-text where supported
- Basic API tests and GitHub Actions CI

## Run locally

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000.

## Environment variables

- `GEMINI_API_KEY` — Gemini API key (primary provider).
- `GEMINI_MODEL` — optional Gemini model; defaults to `gemini-2.5-flash`.
- `ONEAIAPIKEY` — optional One AI API key.
- `ONEAI_BASE_URL` — exact OpenAI-compatible API base URL supplied by the One AI provider.
- `ONEAI_MODEL` — model identifier supplied by the provider.
- `CORS_ORIGINS` — comma-separated allowed origins; configure this for production.

Set secrets in the hosting provider's environment settings. Do not commit real API keys.

## Current limitations

Persistent database memory, user authentication, web research, and file analysis are not implemented in this migration yet. Browser voice input uses speech recognition where the browser supports it; it is not server-side voice generation. Android APK packaging is intentionally out of scope for this branch.
