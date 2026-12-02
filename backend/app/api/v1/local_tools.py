"""Local-only grammar and writing utility endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.app.schemas.models import (
    LocalContinueRequest,
    LocalWritingToolRequest,
    SummarizeRequest,
    TranslateRequest,
)
from backend.app.services import local_writing_tools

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
