"""Detection service wrapper with persistence and report export."""

from __future__ import annotations

from backend.app.core.config import settings
from backend.app.schemas.models import DetectRequest
from backend.app.services import history_service
from backend.app.services.model_service import get_detector
from detection_engine.reports import save_report


def analyse(request: DetectRequest) -> dict:
    detector = get_detector()
    report = detector.analyse(
        request.text,
        include_sentences=request.include_sentences,
        include_paragraphs=request.include_paragraphs,
    )
    paths = save_report(report, settings.storage_dir / "reports")
    session_id = history_service.save_detection_session(report, str(paths["html"]))
    report["session_id"] = session_id
    report["report_files"] = {key: str(value) for key, value in paths.items()}
    report["report_urls"] = {
        "json": f"{settings.api_prefix}/detect/report/{report['report_id']}",
        "html": f"{settings.api_prefix}/detect/report/{report['report_id']}/html",
    }
    return report


def get_report(report_id: str) -> dict | None:
    row = history_service.get_detection_by_report_id(report_id)
    return row["report"] if row else None