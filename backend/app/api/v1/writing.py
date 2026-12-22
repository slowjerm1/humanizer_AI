"""Writing endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ai_engine.evaluation import evaluate_modes
from backend.app.schemas.models import (
    EvaluateWritingRequest,
    InteractiveParaphraseRequest,
    RewriteSectionsRequest,
    UndetectableRequest,
    WriteRequest,
)
from backend.app.services import (
    academic_service,
    human_written_service,
    interactive_service,
    paraphrase_service,
    section_rewrite_service,
    undetectable_service,
    writing_service,
)
from backend.app.services.model_service import get_engine

router = APIRouter(tags=["writing"])


@router.post("/write")
def write(request: WriteRequest) -> dict:
    # Sync handler: FastAPI runs it in a worker thread, so a slow local/cloud
    # model call never blocks the event loop (which would freeze every other
    # request, including /health).
    return writing_service.write(request)


@router.post("/undetectable")
def undetectable(request: UndetectableRequest) -> dict:
    """Rewrite until the local detector reads it as human (best-of-N loop).

    Each attempt is scored by the detection engine; the lowest-AI candidate that
    still preserves meaning is kept. Sync handler: the loop is CPU-heavy and runs
    in FastAPI's threadpool rather than blocking the event loop.
    """
    return undetectable_service.humanize_undetectable(request)


@router.post("/rewrite/sections")
def rewrite_sections(request: RewriteSectionsRequest) -> dict:
    """Rewrite selected sentences in place, retrying until each reads as human."""
    try:
        return section_rewrite_service.rewrite_sections(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/humanize")
def humanize(request: WriteRequest) -> dict:
    return human_written_service.humanize(request)


@router.post("/paraphrase")
def paraphrase(request: WriteRequest) -> dict:
    return paraphrase_service.paraphrase(request)


@router.post("/paraphrase/interactive")
def paraphrase_interactive(request: InteractiveParaphraseRequest) -> dict:
    """Paraphrase and return clickable tokens with alternatives that fit."""
    return interactive_service.paraphrase(request)


@router.post("/paraphrase/compare")
def paraphrase_compare(request: InteractiveParaphraseRequest) -> dict:
    """The same text in four modes, using only the built-in engine."""
    return interactive_service.compare(request)


@router.post("/academic")
def academic(request: WriteRequest) -> dict:
    return academic_service.academic_write(request)


@router.post("/evaluate/writing")
def evaluate_writing(request: EvaluateWritingRequest) -> dict:
    return evaluate_modes(get_engine(), request.text, request.modes)