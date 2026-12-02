"""Shared writing service used by all writing endpoints."""

from __future__ import annotations

import hashlib
import time

from ai_engine.quality import quality_check
from backend.app.core.config import settings
from backend.app.schemas.models import WriteRequest
from backend.app.services import cache_service, history_service
from backend.app.services.model_service import engine_fingerprint, get_engine


def _changes(result) -> list[dict]:
    return [
        {
            "transform": change.transform,
            "source": change.source,
            "target": change.target,
            "count": change.count,
        }
        for change in result.changes
    ]


def write(request: WriteRequest, mode_override: str | None = None) -> dict:
    config = request.to_config()
    if mode_override:
        config.mode = config.mode.__class__(mode_override)
    engine = get_engine()
    config_dict = config.to_dict()
    text_hash = hashlib.sha256(request.text.encode("utf-8")).hexdigest()
    cache_key = cache_service.make_key(
        {
            "text_sha256": text_hash,
            "config": config_dict,
            "engine": engine_fingerprint(),
        }
    )
    use_cache = len(request.text) >= settings.cache_min_chars
    started = time.perf_counter()
    cached = cache_service.get("writing", cache_key) if use_cache else None
    if isinstance(cached, dict) and {"text", "changes", "warnings", "quality"} <= set(cached):
        output_text = cached["text"]
        changes = cached["changes"]
        warnings = cached["warnings"]
        quality = cached["quality"]
        cache_hit = True
    else:
        result = engine.process(request.text, config)
        output_text = result.text
        changes = _changes(result)
        warnings = result.warnings
        quality = quality_check(request.text, output_text)
        cache_hit = False
        if use_cache:
            cache_service.set(
                "writing",
                cache_key,
                {
                    "text": output_text,
                    "changes": changes,
                    "warnings": warnings,
                    "quality": quality,
                },
            )
    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    history_service.save_writing_session(
        mode=config.mode.value,
        original_text=request.text,
        output_text=output_text,
        config=config_dict,
        changes=changes,
        warnings=warnings,
        duration_ms=duration_ms,
    )
    return {
        "mode": config.mode.value,
        "policy": config.policy(),
        "config": config_dict,
        "original": request.text,
        "text": output_text,
        "changes": changes,
        "warnings": warnings,
        "quality": quality,
        "duration_ms": duration_ms,
        "cached": cache_hit,
    }
