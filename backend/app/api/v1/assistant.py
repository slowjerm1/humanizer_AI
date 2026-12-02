"""Competitor-parity endpoints: readiness panel, auto-fix loop, originality."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ai_engine.readiness import readiness_audit
from backend.app.core.config import settings
from backend.app.schemas.models import (
    CoachRequest,
    ContinueRequest,
    DeepPlanRequest,
    DeepRequest,
    PlagiarismRequest,
    QuotesRequest,
    RetoneRequest,
    SynonymRequest,
)
from backend.app.services import (
    coach_service,
    continuation_service,
    deep_service,
    grammar_service,
    plagiarism_service,
    synonym_service,
)
from backend.app.services.llm_backends import LLMUnavailable

router = APIRouter(tags=["assistant"])


@router.post("/readiness")
async def readiness(payload: QuotesRequest) -> dict:
    """Explain what makes a text read as machine-written, with actions."""
    return readiness_audit(payload.text)


@router.post("/coach")
async def coach(payload: CoachRequest) -> dict:
    """Rewrite, re-audit and repeat until the audit is clean or budget runs out."""
    return coach_service.coach(payload)


@router.get("/deep/status")
async def deep_status() -> dict:
    """Whether a local generative model is configured, reachable and pulled."""
    try:
        return deep_service.status()
    except LLMUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/deep/plan")
async def deep_plan(payload: DeepPlanRequest) -> dict:
    """Dry run: score each sentence and show which ones Deep Humanize would send."""
    return deep_service.plan(payload.text, payload.threshold, payload.max_sentences)


@router.post("/deep/rewrite")
async def deep_rewrite(payload: DeepRequest) -> dict:
    """Rewrite only the sentences that score as AI-like, using a local model."""
    if not settings.llm_enabled:
        raise HTTPException(
            status_code=503,
            detail=(
                "Deep Humanize is switched off. Set HUMANISEAI_LLM_ENABLED=1 "
                "and point HUMANISEAI_OLLAMA_URL at your local model server. "
                "The deterministic modes work without it."
            ),
        )
    mode = payload.mode.value
    if payload.preset is not None:
        preset = coach_service.TONE_PRESETS.get(payload.preset.value)
        if preset is None:
            raise HTTPException(status_code=400, detail="Unknown tone preset.")
        mode = preset["mode"]
    try:
        return deep_service.deep_humanize(
            payload.text,
            mode=deep_service.resolve_mode(mode),
            threshold=payload.threshold,
            max_sentences=payload.max_sentences,
            seed=payload.seed,
            backend_name=payload.backend,
            force_sentences=payload.sentences,
        )
    except LLMUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/plagiarism/check")
async def plagiarism(payload: PlagiarismRequest) -> dict:
    sources = [source.model_dump() for source in payload.sources]
    if payload.folder:
        try:
            sources.extend(plagiarism_service.load_source_folder(payload.folder))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not sources:
        raise HTTPException(
            status_code=400,
            detail=(
                "No comparison sources. Supply `sources` or a local `folder` of .txt/.md/"
                ".docx/.pdf files. This check never searches the web."
            ),
        )
    return plagiarism_service.compare_with_sources(payload.text, sources)


@router.get("/tones")
async def tones() -> dict:
    """Named tone presets, with the mode each one selects."""
    return {"presets": coach_service.tone_presets()}


@router.post("/retone")
async def retone(payload: RetoneRequest) -> dict:
    """One-click rewrite to a named voice, with before/after evidence."""
    try:
        return coach_service.retone(
            payload.text,
            payload.preset.value,
            max_attempts=payload.max_attempts,
            rewrite_level=payload.rewrite_level,
        )
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=f"Unknown tone preset: {exc}") from exc


@router.post("/grammar/check")
async def grammar_check(payload: QuotesRequest) -> dict:
    """List grammar defects with a suggested repair each."""
    return grammar_service.check(payload.text)


@router.post("/grammar/fix")
async def grammar_fix(payload: QuotesRequest) -> dict:
    """Apply the unambiguous repairs and report before/after counts."""
    return grammar_service.fix(payload.text)


@router.post("/synonyms")
async def synonyms(payload: SynonymRequest) -> dict:
    """Same-class alternatives for a word, or every replaceable word."""
    if payload.word:
        return synonym_service.alternatives(payload.word, payload.text, payload.limit)
    return synonym_service.annotate(payload.text, payload.limit)


@router.post("/continue")
async def continue_writing(payload: ContinueRequest) -> dict:
    """Scaffold the next sentence honestly, without inventing facts."""
    return continuation_service.continue_writing(payload.text, payload.context)


@router.post("/quotes")
async def quotes(payload: QuotesRequest) -> dict:
    return plagiarism_service.quoted_passages(payload.text)
