"""Writing tools: grammar, summary, review, readiness, auto-fix loop, originality."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ai_engine.proofreader import proofread
from ai_engine.readiness import readiness_audit
from ai_engine.summarizer import summarize
from ai_engine.writing_review import review
from backend.app.schemas.models import (
    CoachRequest,
    ContinueRequest,
    PlagiarismRequest,
    ProofreadRequest,
    QuotesRequest,
    SummarizeRequest,
    WritingReviewRequest,
)
from backend.app.services import coach_service, continuation_service, plagiarism_service

router = APIRouter(tags=["assistant"])


@router.post("/grammar/check")
def grammar_check(payload: ProofreadRequest) -> dict:
    """Spelling, grammar, word choice, punctuation and style, fully offline."""
    return proofread(payload.text, payload.dialect, payload.ignore, payload.style)


@router.post("/summarize")
def summarize_text(payload: SummarizeRequest) -> dict:
    """Pick the sentences that carry the argument, word for word."""
    return summarize(payload.text, payload.length, payload.focus)


@router.post("/writing/review")
def writing_review(payload: WritingReviewRequest) -> dict:
    """Score a draft for its audience and point at the sentences to work on."""
    return review(payload.text, payload.audience, payload.dialect)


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
