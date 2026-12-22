"""Background-job endpoints: submit, poll, stream and cancel.

A rewrite that may take a while is submitted here and collected later, so the
client is never left holding a slow request open. ``/jobs/{id}/events`` streams
progress as server-sent events until the job reaches a terminal state.
"""

from __future__ import annotations

import asyncio
import json
import time

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend.app.schemas.models import BatchWriteRequest, WriteRequest
from backend.app.services import job_service

router = APIRouter(tags=["jobs"])

_EVENT_TIMEOUT_SECONDS = 300
_POLL_INTERVAL_SECONDS = 0.25


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


@router.post("/jobs/write")
def submit_write(request: WriteRequest) -> dict:
    return job_service.submit_write(request.model_dump(mode="json"))


@router.post("/jobs/batch")
def submit_batch(request: BatchWriteRequest) -> dict:
    items = [item.model_dump(mode="json") for item in request.items]
    return job_service.submit_batch(items)


@router.get("/jobs")
def list_jobs(
    limit: int = Query(default=50, ge=1, le=200),
    status: str | None = Query(default=None),
) -> dict:
    jobs = job_service.list_jobs(limit, status)
    return {"jobs": jobs, "count": len(jobs)}


@router.get("/jobs/stats")
def job_stats() -> dict:
    return job_service.stats()


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = job_service.cancel(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = job_service.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


async def _stream_events(job_id: str):
    deadline = time.monotonic() + _EVENT_TIMEOUT_SECONDS
    last: dict | None = None
    while True:
        job = job_service.get(job_id)
        if job is None:
            yield _sse({"status": "missing", "error": "Job not found"})
            return
        # The terminal event carries the result exactly once and ends the stream.
        if job["status"] in job_service.TERMINAL:
            yield _sse(
                {
                    "status": job["status"],
                    "completed": job["completed"],
                    "total": job["total"],
                    "message": job["message"],
                    "result": job["result"],
                    "error": job["error"],
                }
            )
            return
        snapshot = {
            "status": job["status"],
            "completed": job["completed"],
            "total": job["total"],
            "message": job["message"],
        }
        if snapshot != last:
            yield _sse(snapshot)
            last = snapshot
        if time.monotonic() > deadline:
            yield _sse({"status": "timeout", "message": "Still running"})
            return
        await asyncio.sleep(_POLL_INTERVAL_SECONDS)


@router.get("/jobs/{job_id}/events")
async def job_events(job_id: str):
    if job_service.get(job_id) is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return StreamingResponse(
        _stream_events(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
