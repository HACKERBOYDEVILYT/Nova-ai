# JARVIS X

Mobile-first Bengali/English AI assistant with FastAPI, SQLite conversation memory, Gemini primary + OpenAI-compatible One AI fallback, web research, document extraction, and browser voice input/output.

## Features
- Streaming chat with Gemini primary and optional One AI fallback.
- SQLite-backed conversation history and reusable notes API.
- Web research endpoint powered by DuckDuckGo results.
- Upload and extract TXT, Markdown, CSV, JSON, PDF, DOCX and XLSX files (8 MB limit).
- Browser speech-to-text where supported and speech synthesis for spoken replies.
- Mobile-first PWA shell, health endpoint and GitHub Actions tests.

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
- `ONEAIAPIKEY`, `ONEAI_BASE_URL`, `ONEAI_MODEL` (optional fallback; exact values from provider dashboard)
- `JARVIS_DB_PATH` (SQLite file path)
- `CORS_ORIGINS` (comma-separated allowed origins)

Never put API keys in frontend code or commit real keys.

## Deploy
A Render Blueprint is provided in `render.yaml`. Create a Web Service from this repository and set the AI keys in Render's Environment settings. The blueprint uses the free instance plan where available. Free instances have ephemeral storage: SQLite conversation memory can be lost when the instance restarts or redeploys. Durable cloud memory requires a persistent disk (paid on Render) or a separately provisioned managed PostgreSQL/Supabase database. Do not assume GitHub Secrets are copied into Render; set provider secrets there separately.

## Security and limits
Uploads are limited to 8 MB and supported file extensions. Extracted content is truncated before being sent to the AI. Research results and uploaded documents are untrusted data. Current session IDs are client-generated, not authentication; this is a single-user starter and should not be exposed as a multi-user service without authentication, rate limiting and per-user authorization.

## Voice
Speech recognition and speech synthesis are browser features; availability varies by browser and iOS Safari version. This is not a native always-listening assistant.

## Not included
Android APK packaging and autonomous editing/actions in external services are intentionally out of scope.
