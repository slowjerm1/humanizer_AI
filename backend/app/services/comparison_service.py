"""Comparison service."""

from __future__ import annotations

from ai_engine.comparison import compare_texts
from ai_engine.quality import quality_check
from backend.app.schemas.models import CompareRequest
from backend.app.services import history_service


def compare(request: CompareRequest) -> dict:
    result = compare_texts(request.original, request.revised)
    result["quality"] = quality_check(request.original, request.revised)
    comparison_id = history_service.save_comparison(request.original, request.revised, result)
    return {"comparison_id": comparison_id, **result}