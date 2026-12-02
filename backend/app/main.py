"""HumaniseAI FastAPI application.

Run locally with:

    uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

The API and the local web interface are served from the same process.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.v1 import (
    assistant,
    comparison,
    config,
    detection,
    documents,
    history,
    local_tools,
    models,
    system,
    writing,
)
from backend.app.core.config import settings
from backend.app.database import db

BASE_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_directories()
    db.init_db()
    db.log("info", "HumaniseAI started", {"version": settings.version})
    yield
    db.close_connections()


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description=(
        "Local AI writing and text intelligence platform. Deterministic, "
        "privacy-preserving, and free of third-party LLM dependencies."
    ),
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get(f"{settings.api_prefix}/health", tags=["system"])
async def health() -> dict:
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.version,
        "engine": "deterministic-local",
        "third_party_llm": False,
    }


for router in (
    config.router,
    writing.router,
    detection.router,
    comparison.router,
    documents.router,
    history.router,
    local_tools.router,
    models.router,
    system.router,
    assistant.router,
):
    app.include_router(router, prefix=settings.api_prefix)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")