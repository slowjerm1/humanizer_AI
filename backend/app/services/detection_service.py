"""Detection service wrapper with persistence and report export."""

from __future__ import annotations

import hashlib

from ai_engine.readiness import readiness_audit
from backend.app.core.config import settings
from backend.app.database import db
from backend.app.schemas.models import DetectRequest
from backend.app.services import cache_service, history_service
from backend.app.services.model_service import detector_fingerprint, get_detector
from detection_engine.reports import new_report_id, save_report


def analyse(request: DetectRequest) -> dict:
    detector = get_detector()
    text_hash = hashlib.sha256(request.text.encode("utf-8")).hexdigest()
    cache_key = cache_service.make_key(
        {
            "text_sha256": text_hash,
            "include_sentences": request.include_sentences,
            "include_paragraphs": request.include_paragraphs,
            "include_readiness": request.include_readiness,
            "include_external": request.include_external,
            "detector": detector_fingerprint(),
        }
    )
    use_cache = len(request.text) >= settings.cache_min_chars
    cached = cache_service.get("detection", cache_key) if use_cache else None
    if isinstance(cached, dict):
        report = dict(cached)
        report["report_id"] = new_report_id()
        report["created_at"] = db.utcnow()
        report["cached"] = True
    else:
        report = detector.analyse(
            request.text,
            include_sentences=request.include_sentences,
            include_paragraphs=request.include_paragraphs,
            include_external=request.include_external,
        )
        if request.include_readiness:
            # "Why?" panel: measurable properties plus concrete editing actions.
            report["readiness"] = readiness_audit(request.text)
        report["cached"] = False
        if use_cache:
            cache_service.set("detection", cache_key, report)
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
