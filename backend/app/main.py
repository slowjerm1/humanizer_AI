"""FastAPI application used by the React/Vite client and Express compatibility API."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.v1 import (
    assistant,
    comparison,
    config,
    detection,
    documents,
    evals,
    history,
    jobs,
    models,
    prompts,
    registry,
    retrieval,
    system,
    traces,
    training,
    writing,
)
from backend.app.core.config import settings
from backend.app.database import db
from backend.app.services import job_service, prompt_service, registry_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_directories()
    db.init_db()
    # A job left queued/running by a previous process has no live worker.
    job_service.recover()
    # Seed the versioned registries from what the codebase is actually serving.
    # Best-effort: a missing artifact must not stop the API from starting.
    for seed in (prompt_service.ensure_defaults, registry_service.ensure_defaults):
        try:
            seed()
        except Exception as exc:  # noqa: BLE001 - seeding is advisory
            db.log("warning", f"Registry seeding failed: {exc}")
    db.log("info", "HumaniseAI API started", {"version": settings.version})
    yield
    db.close_connections()


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description=(
        "Local AI writing, detection, document processing and model-training API. "
        "The React/Vite application is the sole user interface."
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
    config.router, writing.router, detection.router, comparison.router,
    documents.router, history.router, models.router, system.router,
    assistant.router, training.router, traces.router, evals.router,
    prompts.router, registry.router, jobs.router, retrieval.router,
):
    app.include_router(router, prefix=settings.api_prefix)
