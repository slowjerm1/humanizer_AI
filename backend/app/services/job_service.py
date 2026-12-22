"""Background job queue for slow rewrites and batch transforms.

A local or cloud rewrite can take seconds; a batch of documents can take
minutes. Instead of holding an HTTP request open for that long, the work is
submitted as a job and the client polls ``/jobs/{id}`` or subscribes to its
event stream. Jobs live in SQLite so their status survives a page reload, and a
small thread pool runs them off the request path.

A job left ``queued`` or ``running`` by a previous process cannot have a live
worker, so :func:`recover` marks it ``interrupted`` at startup rather than
letting a client wait on it forever.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from backend.app.core.config import settings
from backend.app.database import db

KIND_WRITE = "write"
KIND_BATCH = "batch"

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"
INTERRUPTED = "interrupted"

TERMINAL = frozenset({DONE, FAILED, CANCELLED, INTERRUPTED})

_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


class _Cancelled(Exception):
    """Raised inside a worker when the job was cancelled between items."""


def _pool() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            workers = settings.batch_workers or 2
            _executor = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="job")
        return _executor


def _decode(row: dict) -> dict:
    row["payload"] = db.decode_json(row.get("payload"), {}) or {}
    row["result"] = db.decode_json(row.get("result"), None)
    return row


def _update(job_id: str, **fields: Any) -> None:
    if not fields:
        return
    assignments = ", ".join(f"{name} = ?" for name in fields)
    db.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", (*fields.values(), job_id))


def get(job_id: str) -> dict | None:
    row = db.fetch_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    return _decode(row) if row else None


def list_jobs(limit: int = 50, status: str | None = None) -> list[dict]:
    if status:
        rows = db.fetch_all(
            "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
            (status, max(1, min(int(limit), 200))),
        )
    else:
        rows = db.fetch_all(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
            (max(1, min(int(limit), 200)),),
        )
    return [_decode(row) for row in rows]


def stats() -> dict:
    rows = db.fetch_all("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
    counts = {row["status"]: row["n"] for row in rows}
    return {"by_status": counts, "total": sum(counts.values())}


def submit(kind: str, payload: dict, total: int = 1) -> dict:
    """Create a job row and schedule it. Returns the queued job."""
    job_id = db.insert(
        "jobs",
        {
            "kind": kind,
            "status": QUEUED,
            "payload": json.dumps(payload),
            "total": max(1, int(total)),
            "completed": 0,
            "message": "queued",
            "created_at": db.utcnow(),
        },
    )
    _pool().submit(_run, job_id)
    return get(job_id)


def submit_write(payload: dict) -> dict:
    return submit(KIND_WRITE, payload, total=1)


def submit_batch(items: list[dict]) -> dict:
    return submit(KIND_BATCH, {"items": items}, total=max(1, len(items)))


def cancel(job_id: str) -> dict | None:
    """Cancel a job that has not finished. A running job stops after its item."""
    job = get(job_id)
    if job is None:
        return None
    if job["status"] in TERMINAL:
        return job
    _update(job_id, status=CANCELLED, message="cancelled", finished_at=db.utcnow())
    return get(job_id)


def recover() -> int:
    """Mark jobs orphaned by a previous process as interrupted."""
    with db.connect() as connection:
        cursor = connection.execute(
            "UPDATE jobs SET status = ?, message = 'interrupted by restart', finished_at = ?"
            " WHERE status IN (?, ?)",
            (INTERRUPTED, db.utcnow(), QUEUED, RUNNING),
        )
        connection.commit()
        return cursor.rowcount


def _is_cancelled(job_id: str) -> bool:
    row = db.fetch_one("SELECT status FROM jobs WHERE id = ?", (job_id,))
    return bool(row) and row["status"] == CANCELLED


def _run(job_id: str) -> None:
    job = get(job_id)
    if job is None or job["status"] == CANCELLED:
        return
    _update(job_id, status=RUNNING, message="running", started_at=db.utcnow())
    try:
        if job["kind"] == KIND_BATCH:
            result = _run_batch(job_id, job["payload"])
        else:
            result = _run_write(job["payload"])
    except _Cancelled:
        _update(job_id, status=CANCELLED, message="cancelled", finished_at=db.utcnow())
    except Exception as exc:  # noqa: BLE001 - a failing job must not kill the worker
        _update(job_id, status=FAILED, error=str(exc), message="failed", finished_at=db.utcnow())
    else:
        _update(
            job_id,
            status=DONE,
            result=json.dumps(result),
            completed=job["total"],
            message="done",
            finished_at=db.utcnow(),
        )


def _run_write(payload: dict) -> dict:
    from backend.app.schemas.models import WriteRequest
    from backend.app.services import writing_service

    return writing_service.write(WriteRequest(**payload))


def _run_batch(job_id: str, payload: dict) -> dict:
    from backend.app.schemas.models import WriteRequest
    from backend.app.services import writing_service

    items = payload.get("items") or []
    results: list[dict] = []
    for index, item in enumerate(items, start=1):
        if _is_cancelled(job_id):
            raise _Cancelled()
        try:
            results.append({"ok": True, "result": writing_service.write(WriteRequest(**item))})
        except Exception as exc:  # noqa: BLE001 - one bad item must not fail the batch
            results.append({"ok": False, "error": str(exc)})
        _update(job_id, completed=index, message=f"{index} of {len(items)}")
    return {"items": results, "count": len(results)}
