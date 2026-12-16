# JARVIS X

Mobile-first Bengali/English AI assistant with FastAPI, SQLite conversation memory, Gemini primary + OpenAI-compatible One AI fallback, web research, document extraction, and browser voice input/output.

## Features
- Streaming chat with Gemini primary and optional One AI fallback.
- SQLite-backed chat history and reusable notes.
- Web search endpoint powered by DuckDuckGo results.
- Upload and extract TXT, Markdown, CSV, JSON, PDF, DOCX and XLSX files (8 MB limit).
- Browser speech-to-text where supported and speech synthesis for spoken replies.
- PWA shell for mobile Safari/compatible browsers.
- Health endpoint and GitHub Actions tests.

## Run
Python 3.11+:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Open http://localhost:8000.

## Environment
- `GEMINI_API_KEY` (primary)
- `GEMINI_MODEL` (default gemini-2.5-flash)
- `ONEAIAPIKEY`, `ONEAI_BASE_URL`, `ONEAI_MODEL` (optional fallback; use exact values from provider dashboard)
- `JARVIS_DB_PATH` (SQLite database file)
- `CORS_ORIGINS` (comma-separated allowed origins)

Never put API keys in frontend code or commit real keys.

## Deploy
A Render Blueprint is provided in `render.yaml`. Create a new Web Service from this repository and set the secrets in Render's environment dashboard. The blueprint requests a persistent disk for SQLite. Free hosting availability and persistent-disk pricing/eligibility depend on Render's current plan; verify before creating the service. GitHub Secrets are not automatically copied to Render.

## Security and limits
Uploads are limited to 8 MB and supported file extensions. Extracted content is truncated before use. Research results are untrusted external content. Add authentication and per-user authorization before exposing this publicly to multiple users; current session IDs are client-generated and are not an authentication boundary.

## Voice
Speech recognition and speech synthesis are browser features and availability varies, especially on iOS Safari. This is not a native always-listening assistant.

## Not included
Android APK packaging is intentionally out of scope. Live code editing of external repositories and autonomous actions are not enabled.
