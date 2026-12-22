"""Competitor-parity endpoints: readiness panel, auto-fix loop, originality."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ai_engine.readiness import readiness_audit
from backend.app.schemas.models import (
    CoachRequest,
    ContinueRequest,
    PlagiarismRequest,
    QuotesRequest,
)
from backend.app.services import coach_service, continuation_service, plagiarism_service

router = APIRouter(tags=["assistant"])


@router.post("/readiness")
def readiness(payload: QuotesRequest) -> dict:
    """Explain what makes a text read as machine-written, with actions."""
    return readiness_audit(payload.text)


@router.post("/coach")
def coach(payload: CoachRequest) -> dict:
    # Sync handler: the rewrite/re-detect loop is heavy, so it runs in the
    # threadpool rather than blocking the event loop.
    return coach_service.coach(payload)


@router.post("/plagiarism/check")
def plagiarism(payload: PlagiarismRequest) -> dict:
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
                ".doc/.docx/.pdf files. This check never searches the web."
            ),
        )
    return plagiarism_service.compare_with_sources(payload.text, sources)


@router.post("/continue")
async def continue_writing(payload: ContinueRequest) -> dict:
    """Scaffold the next sentence honestly, without inventing facts."""
    return continuation_service.continue_writing(payload.text, payload.context)


@router.post("/quotes")
async def quotes(payload: QuotesRequest) -> dict:
    return plagiarism_service.quoted_passages(payload.text)
