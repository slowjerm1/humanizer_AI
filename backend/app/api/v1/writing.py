"""Writing endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas.models import WriteRequest
from backend.app.services import (
    academic_service,
    human_written_service,
    paraphrase_service,
    writing_service,
)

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