"""Quality-assurance service."""

from __future__ import annotations

from ai_engine.quality import quality_check
from backend.app.schemas.models import QualityRequest
from backend.app.services import history_service


def check(request: QualityRequest) -> dict:
    report = quality_check(request.original, request.revised)
    report_id = history_service.save_quality_report(report)
    return {"quality_report_id": report_id, **report}