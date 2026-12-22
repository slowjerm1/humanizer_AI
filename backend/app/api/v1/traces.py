"""Run-trace observability endpoints.

Expose the traces recorded by ``observability_service`` so the UI (and MCP
clients) can inspect what actually happened on the server: which engine ran,
whether a fallback occurred, cache behaviour and per-kind latency.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.app.core.config import settings
from backend.app.services import observability_service

router = APIRouter(tags=["observability"])


@router.get("/traces")
def list_traces(
    kind: str | None = Query(default=None, description="writing | detection"),
    status: str | None = Query(default=None, description="ok | error"),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict:
    traces = observability_service.recent_traces(kind=kind, status=status, limit=limit)
    return {"traces": traces, "count": len(traces), "enabled": settings.traces_enabled}


@router.get("/traces/summary")
def traces_summary(window_days: int = Query(default=7, ge=1, le=365)) -> dict:
    summary = observability_service.trace_summary(window_days=window_days)
    summary["enabled"] = settings.traces_enabled
    return summary


@router.get("/traces/{trace_id}")
def get_trace(trace_id: str) -> dict:
    trace = observability_service.get_trace(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"Trace not found: {trace_id}")
    return trace


@router.post("/traces/prune")
def prune_traces(keep_days: int | None = Query(default=None, ge=1, le=3650)) -> dict:
    removed = observability_service.prune(keep_days or settings.traces_keep_days)
    return {"removed": removed}
