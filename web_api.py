"""FastAPI service for serving a trained NOVA ZERO checkpoint.

Run locally:
    uvicorn web_api:app --host 0.0.0.0 --port 8000

Set NOVA_CHECKPOINT and NOVA_TOKENIZER to trained artifact paths.
The server deliberately refuses chat requests until a trained checkpoint exists.
"""

import os
import threading
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tokenizer import NOVATokenizer
from transformer import NOVAConfig, NOVAZero

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
CHECKPOINT_PATH = Path(os.getenv("NOVA_CHECKPOINT", "checkpoints/best.pt"))
TOKENIZER_PATH = Path(os.getenv("NOVA_TOKENIZER", "nova_vocab.json"))
MAX_PROMPT_CHARS = int(os.getenv("NOVA_MAX_PROMPT_CHARS", "1200"))

app = FastAPI(
    title="NOVA ZERO API",
    version="1.0.0",
    description="Inference API for the scratch-built NOVA ZERO Transformer.",
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("NOVA_ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

_model = None
_tokenizer = None
_model_lock = threading.Lock()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1200)
    max_new_tokens: int = Field(default=160, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.0, le=1.5)
    top_k: int = Field(default=40, ge=0, le=100)


class ChatResponse(BaseModel):
    reply: str
    model: str = "NOVA ZERO"
    trained_checkpoint: bool = True


def artifacts_status():
    return {
        "checkpoint_found": CHECKPOINT_PATH.is_file(),
        "tokenizer_found": TOKENIZER_PATH.is_file(),
        "ready": CHECKPOINT_PATH.is_file() and TOKENIZER_PATH.is_file(),
    }


def load_model():
    global _model, _tokenizer

    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer

    with _model_lock:
        if _model is not None and _tokenizer is not None:
            return _model, _tokenizer

        status = artifacts_status()
        if not status["ready"]:
            raise HTTPException(
                status_code=503,
                detail=(
                    "NOVA ZERO is not trained or its artifacts are missing. "
                    "Provide checkpoints/best.pt and nova_vocab.json."
                ),
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            tokenizer = NOVATokenizer()
            tokenizer.load(str(TOKENIZER_PATH))

            checkpoint = torch.load(
                str(CHECKPOINT_PATH),
                map_location=device,
                weights_only=True,
            )
            config = NOVAConfig(**checkpoint["config"])

            if len(tokenizer.vocab) != config.vocab_size:
                raise ValueError("Tokenizer vocabulary does not match checkpoint.")

            model = NOVAZero(config).to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()

        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not load NOVA ZERO artifacts: {type(exc).__name__}: {exc}",
            ) from exc

        _model, _tokenizer = model, tokenizer
        return _model, _tokenizer


@app.get("/api/health")
def health():
    status = artifacts_status()
    return {
        "service": "NOVA ZERO",
        "status": "ready" if status["ready"] else "awaiting_model",
        **status,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")
    if len(message) > MAX_PROMPT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Message is too long. Limit: {MAX_PROMPT_CHARS} characters.",
        )

    model, tokenizer = load_model()

    unknown_id = tokenizer.vocab["<UNK>"]
    encoded = tokenizer.encode(message, add_special_tokens=False)
    if not encoded or all(token_id == unknown_id for token_id in encoded):
        raise HTTPException(
            status_code=422,
            detail="Message contains no characters known by this model's tokenizer.",
        )

    device = next(model.parameters()).device
    bos_id = tokenizer.vocab["<BOS>"]
    input_ids = torch.tensor([[bos_id] + encoded], dtype=torch.long, device=device)

    # Keep the most recent context and leave room for generation.
    context_limit = model.config.max_seq_len
    if input_ids.size(1) >= context_limit:
        input_ids = input_ids[:, -(context_limit - 1):]

    try:
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k or None,
            )
        new_ids = output_ids[0, input_ids.size(1):].tolist()
        eos_id = tokenizer.vocab["<EOS>"]
        if eos_id in new_ids:
            new_ids = new_ids[:new_ids.index(eos_id)]
        reply = tokenizer.decode(new_ids).strip()
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Generation failed: {type(exc).__name__}: {exc}",
        ) from exc

    return ChatResponse(reply=reply or "আমি এখনো ভালো উত্তর তৈরি করতে শিখছি।")


if WEB_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(WEB_DIR / "index.html")
