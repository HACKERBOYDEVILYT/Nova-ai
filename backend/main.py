import json
import os
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="JARVIS X API", version="0.2.0")

origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    language: str = Field(default="auto", max_length=16)
    provider: str = Field(default="gemini", pattern="^(gemini|oneai)$")


def configured_providers() -> dict:
    return {
        "gemini": bool(os.getenv("GEMINI_API_KEY")),
        "oneai": bool(os.getenv("ONEAIAPIKEY") and os.getenv("ONEAI_BASE_URL")),
    }


@app.get("/api/health")
async def health():
    providers = configured_providers()
    return {
        "ok": True,
        "app": "JARVIS X",
        "primary_provider": "gemini",
        "providers": providers,
        "ai_configured": any(providers.values()),
    }


async def _gemini_stream(message: str) -> AsyncIterator[str]:
    from google import genai
    from google.genai import types

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Gemini is not configured")
    client = genai.Client(api_key=key)
    stream = await client.aio.models.generate_content_stream(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=message,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are JARVIS X, a capable bilingual personal assistant. "
                "Reply in the user's language, especially Bangla or English. "
                "Be honest about capabilities and never claim an action succeeded "
                "unless a connected tool confirms it."
            ),
            temperature=0.6,
        ),
    )
    async for chunk in stream:
        if chunk.text:
            yield chunk.text


async def _oneai_stream(message: str) -> AsyncIterator[str]:
    from openai import AsyncOpenAI

    key = os.getenv("ONEAIAPIKEY")
    base_url = os.getenv("ONEAI_BASE_URL")
    if not key or not base_url:
        raise RuntimeError("One AI requires ONEAIAPIKEY and ONEAI_BASE_URL")
    client = AsyncOpenAI(api_key=key, base_url=base_url)
    response = await client.chat.completions.create(
        model=os.getenv("ONEAI_MODEL", "deepseek-chat"),
        messages=[
            {"role": "system", "content": "You are JARVIS X, a helpful bilingual assistant. Reply in the user's language."},
            {"role": "user", "content": message},
        ],
        stream=True,
    )
    async for chunk in response:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if isinstance(delta, str) and delta:
            yield delta


async def _reply_stream(payload: ChatRequest) -> AsyncIterator[str]:
    providers = configured_providers()
    preferred = payload.provider
    order = [preferred, "oneai" if preferred == "gemini" else "gemini"]
    errors = []
    for provider in order:
        if not providers[provider]:
            continue
        try:
            source = _gemini_stream(payload.message) if provider == "gemini" else _oneai_stream(payload.message)
            async for piece in source:
                yield piece
            return
        except Exception as exc:
            errors.append(f"{provider}:{type(exc).__name__}")
    raise RuntimeError("No AI provider completed the request (" + ", ".join(errors or ["no provider configured"]) + ")")


@app.post("/api/chat/stream")
async def chat_stream(payload: ChatRequest):
    if not any(configured_providers().values()):
        raise HTTPException(status_code=503, detail="Add GEMINI_API_KEY, or configure ONEAIAPIKEY and ONEAI_BASE_URL.")
    async def events():
        try:
            async for piece in _reply_stream(payload):
                yield "data: " + json.dumps({"text": piece}, ensure_ascii=False) + "\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            yield "data: " + json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n\n"
    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/chat")
async def chat(payload: ChatRequest):
    if not any(configured_providers().values()):
        raise HTTPException(status_code=503, detail="Add GEMINI_API_KEY, or configure ONEAIAPIKEY and ONEAI_BASE_URL.")
    parts = []
    try:
        async for part in _reply_stream(payload):
            parts.append(part)
        return {"reply": "".join(parts)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AI provider error: {str(exc)}")


@app.get("/")
async def home():
    return FileResponse(ROOT / "web" / "index.html")


app.mount("/assets", StaticFiles(directory=ROOT / "web" / "assets"), name="assets")
