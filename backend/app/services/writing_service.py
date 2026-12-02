"""Shared writing service used by all writing endpoints."""

from __future__ import annotations

import time

from ai_engine.quality import quality_check
from backend.app.schemas.models import WriteRequest
from backend.app.services import history_service
from backend.app.services.model_service import get_engine


def write(request: WriteRequest, mode_override: str | None = None) -> dict:
    config = request.to_config()
    if mode_override:
        config.mode = config.mode.__class__(mode_override)
    engine = get_engine()
    started = time.perf_counter()
    result = engine.process(request.text, config)
    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    quality = quality_check(request.text, result.text)
    history_service.save_writing_session(
        mode=config.mode.value,
        original_text=request.text,
        output_text=result.text,
        config=config.to_dict(),
        changes=[
            {
                "transform": change.transform,
                "source": change.source,
                "target": change.target,
                "count": change.count,
            }
            for change in result.changes
        ],
        warnings=result.warnings,
        duration_ms=duration_ms,
    )
    return {
        "mode": config.mode.value,
        "config": config.to_dict(),
        "original": request.text,
        "text": result.text,
        "changes": [
            {
                "transform": change.transform,
                "source": change.source,
                "target": change.target,
                "count": change.count,
            }
            for change in result.changes
        ],
        "warnings": result.warnings,
        "quality": quality,
        "duration_ms": duration_ms,
    }