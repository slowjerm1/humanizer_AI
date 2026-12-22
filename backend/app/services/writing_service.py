"""Shared writing service used by all writing endpoints."""

from __future__ import annotations

import hashlib
import logging
import time

from ai_engine.quality import quality_check
from backend.app.core.config import settings
from backend.app.schemas.models import WriteRequest
from backend.app.services import (
    cache_service,
    history_service,
    observability_service,
    prompt_service,
)
from backend.app.services.model_service import (
    engine_fingerprint,
    get_engine,
    get_ollama_adapter,
    get_writer_chain,
)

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

    # Resolve the active prompt template for this mode from the registry. The
    # adapters prefer this instruction over the one compiled into the code, so a
    # prompt change is a data change. The version is recorded in the run trace.
    prompt_instruction, prompt_version = prompt_service.instruction_for(config.mode.value)
    if prompt_instruction:
        config.extra["prompt_instruction"] = prompt_instruction
        config.extra["prompt_version"] = prompt_version

    use_local_llm = bool(config.use_local_llm)
    use_cloud_llm = bool(request.use_cloud_llm)
    use_crew = bool(getattr(request, "use_crew", False))
    # The LLM writer is the default: when the caller asked for no specific
    # backend, prefer the local Ollama model if it is actually running. This
    # never escalates to a cloud provider (that would send text off the machine
    # unasked) and quietly keeps the deterministic engine when Ollama is down.
    if (
        settings.prefer_local_llm_writer
        and not (use_local_llm or use_cloud_llm or use_crew)
        and get_ollama_adapter().available()
    ):
        use_local_llm = True
    use_llm = use_local_llm or use_cloud_llm or use_crew
    writers = get_writer_chain(
        use_local_llm=use_local_llm,
        use_cloud_llm=use_cloud_llm,
        provider=request.llm_provider,
        model=config.llm_model,
        use_crew=use_crew,
    )
    engine_name = "HumaniseAI Deterministic Writer"

    if use_crew:
        engine_key = f"crew|{settings.ollama_model}"
    elif use_cloud_llm:
        engine_key = f"cloud|{request.llm_provider or settings.cloud_llm_provider}|{config.llm_model or ''}"
    elif use_local_llm:
        engine_key = f"ollama|{config.llm_model or settings.ollama_model}"
    else:
        engine_key = engine_fingerprint()

    config_dict = config.to_dict()
    # The template text lives in the prompt registry; keep its provenance
    # (version) in the request config, not a duplicated copy of the template.
    config_dict.get("extra", {}).pop("prompt_instruction", None)
    text_hash = hashlib.sha256(request.text.encode("utf-8")).hexdigest()
    cache_key = cache_service.make_key(
        {
            "text_sha256": text_hash,
            "config": config_dict,
            "engine": engine_key,
        }
    )
    use_cache = len(request.text) >= settings.cache_min_chars and not use_llm
    # LLM results are not cached by default (model may change); deterministic stays cached.
    started = time.perf_counter()
    steps: list[dict] = []
    failed: list[str] = []
    used_llm = False
    used_local_llm = False
    used_cloud_llm = False
    provider_used: str | None = None
    model_used: str | None = None
    cached = cache_service.get("writing", cache_key) if use_cache else None
    if isinstance(cached, dict) and {"text", "changes", "warnings", "quality"} <= set(cached):
        output_text = cached["text"]
        changes = cached["changes"]
        warnings = cached["warnings"]
        quality = cached["quality"]
        cache_hit = True
        steps.append({"phase": "cache_lookup", "result": "hit"})
    else:
        steps.append({"phase": "cache_lookup", "result": "miss" if use_cache else "skipped"})
        writer = None
        result = None
        inference_started = time.perf_counter()
        for candidate in writers:
            try:
                result = candidate.process(request.text, config)
                writer = candidate
                break
            except Exception as exc:  # noqa: BLE001 - fail over to the next engine
                label = getattr(candidate, "provider", None) or getattr(candidate, "name", "writer")
                logger.warning("Writer %s failed (%s); trying next available engine", label, exc)
                failed.append(str(label))
        if result is None:
            result = get_engine().process(request.text, config)
        # An LLM produced the output only when one was requested and the
        # selected writer is actually a generative adapter.
        used_llm = bool(writer is not None and getattr(writer, "is_generative_llm", False) and use_llm)
        used_cloud_llm = used_llm and bool(getattr(writer, "third_party_llm", False))
        used_local_llm = used_llm and not used_cloud_llm
        provider_used = getattr(writer, "provider", None) if used_cloud_llm else None
        if used_llm:
            engine_name = getattr(writer, "name", engine_name)
            model_used = config.llm_model or getattr(writer, "model", None)
        output_text = result.text
        changes = _changes(result)
        warnings = list(result.warnings)
        steps.append(
            {
                "phase": "inference",
                "engine": engine_name,
                "ms": round((time.perf_counter() - inference_started) * 1000, 2),
                "fallbacks": list(failed),
            }
        )
        if failed and writer is not None:
            used_label = getattr(writer, "provider", None) or getattr(writer, "name", "the next engine")
            warnings.append(
                f"{', '.join(failed)} was unavailable or rate-limited; used {used_label} instead."
            )
        if use_llm and not used_llm:
            warnings.append(
                "A local or cloud LLM was requested but unavailable; deterministic engine was used."
            )
        elif use_cloud_llm and used_local_llm and not failed:
            warnings.append(
                "No cloud provider is configured; the local Ollama model was used instead."
            )
        if used_cloud_llm:
            warnings.append(
                "Cloud LLM in use: the text was sent to a third-party API. "
                "Do not use this mode for confidential or unpublished material without consent."
            )
        if config.mode.value in {"journal", "literature_review"} and not used_llm:
            warnings.append(
                "Deterministic mode only applies conservative language edits. Full journal-style editing or critical literature synthesis requires an available local or cloud model; verify all analysis and references yourself."
            )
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
    if request.custom_instructions.strip() and not used_llm:
        warning = (
            "Task-specific instructions were supplied, but the deterministic writing engine "
            "cannot interpret arbitrary instructions. The result may contain general academic "
            "language edits only; connect and enable an available local or cloud model to perform "
            "the requested task, then review the result."
        )
        if warning not in warnings:
            warnings.append(warning)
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
    trace_id = observability_service.record_run(
        "writing",
        mode=config.mode.value,
        engine=engine_name,
        provider=provider_used,
        model=model_used,
        used_local_llm=used_local_llm,
        used_cloud_llm=used_cloud_llm,
        cached=cache_hit,
        text=request.text,
        duration_ms=duration_ms,
        steps=steps,
        warnings=warnings,
        prompt_version=prompt_version,
        extra={
            "changes": len(changes),
            "quality_status": (quality or {}).get("summary", {}).get("status"),
            "quality_warnings": (quality or {}).get("summary", {}).get("warnings"),
            "requested_llm": use_llm,
        },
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
        "engine": engine_name,
        "used_local_llm": used_local_llm,
        "used_cloud_llm": used_cloud_llm,
        "provider": provider_used,
        "llm_model": model_used,
        "trace_id": trace_id,
    }
