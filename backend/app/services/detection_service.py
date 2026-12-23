"""Detection service wrapper with persistence and report export."""

from __future__ import annotations

import hashlib
import time

from ai_engine.readiness import readiness_audit
from backend.app.core.config import settings
from backend.app.database import db
from backend.app.schemas.models import DetectRequest
from backend.app.services import cache_service, history_service, observability_service
from backend.app.services.model_service import detector_fingerprint, get_detector
from detection_engine.reports import new_report_id, save_report


def _complete(report: dict) -> bool:
    checks = report.get("external_checks") or []
    perplexity = report.get("perplexity") or {"available": False}
    return all(check.get("ok") for check in checks) and not (
        perplexity.get("available") and perplexity.get("perplexity") is None
    )


def analyse(request: DetectRequest) -> dict:
    started = time.perf_counter()
    steps: list[dict] = []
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
        steps.append({"phase": "cache_lookup", "result": "hit"})
    else:
        steps.append({"phase": "cache_lookup", "result": "miss" if use_cache else "skipped"})
        detector_started = time.perf_counter()
        report = detector.analyse(
            request.text,
            include_sentences=request.include_sentences,
            include_paragraphs=request.include_paragraphs,
            include_external=request.include_external,
        )
        steps.append(
            {"phase": "detector", "ms": round((time.perf_counter() - detector_started) * 1000, 2)}
        )
        if request.include_readiness:
            # "Why?" panel: measurable properties plus concrete editing actions.
            report["readiness"] = readiness_audit(request.text)
        report["cached"] = False
        # A model that is still downloading, or was short of memory, gets another
        # chance on the next check instead of a stored "unavailable".
        if use_cache and _complete(report):
            cache_service.set("detection", cache_key, report)
    paths = save_report(report, settings.storage_dir / "reports")
    session_id = history_service.save_detection_session(report, str(paths["html"]))
    report["session_id"] = session_id
    report["report_files"] = {key: str(value) for key, value in paths.items()}
    report["report_urls"] = {
        "json": f"{settings.api_prefix}/detect/report/{report['report_id']}",
        "html": f"{settings.api_prefix}/detect/report/{report['report_id']}/html",
    }
    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    observability_service.record_run(
        "detection",
        engine=detector_fingerprint(),
        cached=bool(report.get("cached")),
        text=request.text,
        duration_ms=duration_ms,
        steps=steps,
        extra={
            "verdict": report.get("category"),
            "ai_probability": round(
                float((report.get("probabilities") or {}).get("ai_generated", 0.0)) / 100.0, 4
            ),
            "include_external": request.include_external,
        },
    )
    return report


def get_report(report_id: str) -> dict | None:
    row = history_service.get_detection_by_report_id(report_id)
    return row["report"] if row else None
