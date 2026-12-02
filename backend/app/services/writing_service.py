"""Shared writing service used by all writing endpoints."""

from __future__ import annotations

import hashlib
import logging
import time

from ai_engine.quality import quality_check
from backend.app.core.config import settings
from backend.app.schemas.models import WriteRequest
from backend.app.services import cache_service, history_service
from backend.app.services.model_service import engine_fingerprint, get_engine, get_writer

logger = logging.getLogger(__name__)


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

    use_llm = bool(config.use_local_llm)
    writer = get_writer(use_local_llm=use_llm)
    engine_name = getattr(writer, "name", "HumaniseAI Deterministic Writer")

    config_dict = config.to_dict()
    text_hash = hashlib.sha256(request.text.encode("utf-8")).hexdigest()
    cache_key = cache_service.make_key(
        {
            "text_sha256": text_hash,
            "config": config_dict,
            "engine": engine_fingerprint() if not use_llm else f"ollama|{config.llm_model or settings.ollama_model}",
        }
    )
    use_cache = len(request.text) >= settings.cache_min_chars and not use_llm
    # LLM results are not cached by default (model may change); deterministic stays cached.
    started = time.perf_counter()
    cached = cache_service.get("writing", cache_key) if use_cache else None
    if isinstance(cached, dict) and {"text", "changes", "warnings", "quality"} <= set(cached):
        output_text = cached["text"]
        changes = cached["changes"]
        warnings = cached["warnings"]
        quality = cached["quality"]
        cache_hit = True
        used_llm = False
    else:
        used_llm = False
        try:
            result = writer.process(request.text, config)
            used_llm = use_llm and hasattr(writer, "name") and "Ollama" in getattr(writer, "name", "")
        except Exception as exc:
            if use_llm:
                logger.warning("Local LLM failed (%s); falling back to deterministic engine", exc)
                result = get_engine().process(request.text, config)
                used_llm = False
            else:
                raise
        output_text = result.text
        changes = _changes(result)
        warnings = list(result.warnings)
        if use_llm and not used_llm:
            warnings.append("Local LLM was requested but unavailable; deterministic engine was used.")
        quality = quality_check(request.text, output_text)
        # Reject local-model output when the deterministic QA layer detects a
        # preservation failure. This is a conservative safety gate, not a
        # semantic-equivalence guarantee.
        if use_llm and used_llm:
            critical_checks = {
                "citation_preservation",
                "numerical_consistency",
                "named_entity_consistency",
                "terminology_consistency",
                "structural_consistency",
                "output_completeness",
            }
            failed_checks = [
                item["check"]
                for item in quality.get("checks", [])
                if item.get("check") in critical_checks and item.get("status") != "pass"
            ]
            if failed_checks:
                logger.warning(
                    "Rejecting local model output after QA checks: %s",
                    ", ".join(failed_checks),
                )
                result = get_engine().process(request.text, config)
                output_text = result.text
                changes = _changes(result)
                warnings = list(result.warnings)
                warnings.append(
                    "Local model output was rejected by preservation checks "
                    f"({', '.join(failed_checks)}); the built-in engine was used."
                )
                quality = quality_check(request.text, output_text)
                used_llm = False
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
        "engine": engine_name if used_llm else "HumaniseAI Deterministic Writer",
        "used_local_llm": used_llm,
    }
