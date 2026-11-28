"""FastAPI app: one page, one JSON endpoint.

    .venv/bin/uvicorn app.ui:app --reload --port 8000
"""

from __future__ import annotations

import vercel_bootstrap  # noqa: F401  -- serverless-only /tmp setup, no-op locally

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from config.settings import get_settings
from generation.client import ConfigurationError
from app.service import Assistant

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="HDFC Mutual Fund Facts Assistant", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_assistant: Assistant | None = None


def get_assistant() -> Assistant:
    global _assistant
    if _assistant is None:
        _assistant = Assistant(get_settings())
    return _assistant


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/ask")
def ask(request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be empty")
    try:
        return get_assistant().answer(question)
    except ConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


__all__ = ["app", "get_assistant"]
