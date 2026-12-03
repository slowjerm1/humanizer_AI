"""Local-only grammar and writing utility endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.app.schemas.models import (
    LocalContinueRequest,
    LocalWritingToolRequest,
    QualityRequest,
    RefineRequest,
    SummarizeRequest,
    TranslateRequest,
)
from backend.app.services import (
    academic_document_review,
    local_writing_tools,
    refinement_service,
    style_diagnostics,
    writing_pattern_review,
)

router = APIRouter(tags=["local-writing-tools"])


def _run(operation, *args):
    try:
        return operation(*args)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/tools/grammar")
async def grammar(payload: LocalWritingToolRequest) -> dict:
    return _run(local_writing_tools.grammar_correct, payload.text, payload.llm_model)


@router.post("/tools/summarize")
async def summarize(payload: SummarizeRequest) -> dict:
    return _run(
        local_writing_tools.summarize,
        payload.text,
        payload.length,
        payload.llm_model,
    )


@router.post("/tools/translate")
async def translate(payload: TranslateRequest) -> dict:
    return _run(
        local_writing_tools.translate,
        payload.text,
        payload.target_language,
        payload.llm_model,
    )


@router.post("/tools/continue")
async def continue_text(payload: LocalContinueRequest) -> dict:
    return _run(
        local_writing_tools.continue_text,
        payload.text,
        payload.context,
        payload.llm_model,
    )


@router.post("/tools/refine")
async def refine(payload: RefineRequest) -> dict:
    return _run(
        refinement_service.refine_text,
        payload.text,
        payload.task,
        payload.llm_model,
    )


@router.post("/tools/diagnose-style")
async def diagnose_style(payload: LocalWritingToolRequest) -> dict:
    return style_diagnostics.analyse_style(payload.text)


@router.post("/tools/refine-all")
async def refine_all(payload: LocalWritingToolRequest) -> dict:
    return _run(
        style_diagnostics.refine_all_modes,
        payload.text,
        payload.llm_model,
    )

@router.post("/tools/academic-scan")
async def academic_scan(payload: LocalWritingToolRequest) -> dict:
    """Run a complete deterministic academic writing and evidence-review scan."""
    return academic_document_review.scan_academic_document(payload.text)


@router.post("/tools/preservation-check")
async def preservation_check(payload: QualityRequest) -> dict:
    """Compare protected content in original and revised research text."""
    return academic_document_review.compare_preservation(payload.original, payload.revised)

@router.post("/tools/scan-writing-patterns")
async def scan_writing_patterns(payload: LocalWritingToolRequest) -> dict:
    """Return sentence-level editorial flags with offsets for in-document highlighting."""
    return writing_pattern_review.scan_writing_patterns(payload.text)

