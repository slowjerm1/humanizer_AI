"""Writing endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from ai_engine.evaluation import evaluate_modes
from backend.app.schemas.models import EvaluateWritingRequest, WriteRequest
from backend.app.services import (
    academic_service,
    human_written_service,
    paraphrase_service,
    writing_service,
)
from backend.app.services.model_service import get_engine

router = APIRouter(tags=["writing"])


@router.post("/write")
async def write(request: WriteRequest) -> dict:
    return writing_service.write(request)


@router.post("/humanize")
async def humanize(request: WriteRequest) -> dict:
    return human_written_service.humanize(request)


@router.post("/paraphrase")
async def paraphrase(request: WriteRequest) -> dict:
    return paraphrase_service.paraphrase(request)


@router.post("/academic")
async def academic(request: WriteRequest) -> dict:
    return academic_service.academic_write(request)


@router.post("/evaluate/writing")
async def evaluate_writing(request: EvaluateWritingRequest) -> dict:
    return evaluate_modes(get_engine(), request.text, request.modes)