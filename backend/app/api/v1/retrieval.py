"""Retrieval endpoints: hybrid search with grounded citations over the library."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from backend.app.schemas.models import IndexRequest, RetrievalSearchRequest
from backend.app.services import document_service, retrieval_service

router = APIRouter(tags=["retrieval"])


@router.post("/retrieval/search")
async def search_library(request: RetrievalSearchRequest) -> dict:
    try:
        return await run_in_threadpool(
            retrieval_service.search, request.query, request.limit, request.document_ids
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/retrieval/index")
async def index_library(request: IndexRequest | None = None) -> dict:
    """Index one document, or rebuild the whole library when none is named."""
    document_id = request.document_id if request else None
    if not document_id:
        return await run_in_threadpool(retrieval_service.reindex_all)
    document = await run_in_threadpool(document_service.get_document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return await run_in_threadpool(
        retrieval_service.index_document, document_id, document.get("text") or "", document["filename"]
    )


@router.get("/retrieval/stats")
async def retrieval_stats() -> dict:
    return retrieval_service.stats()
