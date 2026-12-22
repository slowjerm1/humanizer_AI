"""Comparison and quality-assurance endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas.models import CompareRequest, QualityRequest
from backend.app.services import comparison_service, quality_service

router = APIRouter(tags=["comparison"])


@router.post("/compare")
def compare(request: CompareRequest) -> dict:
    return comparison_service.compare(request)


@router.post("/quality/check")
def quality_check(request: QualityRequest) -> dict:
    # Sync handlers keep the optional grammar/similarity models off the loop.
    return quality_service.check(request)