"""Run-trace observability layer.

Records one trace per writing/detection run so behaviour can be inspected after
the fact: which engine actually produced the output, whether a fallback
happened, how long each phase took and whether the result was served from
cache. Traces store a SHA-256 of the input and its character count, never the
raw text, because the owning feature already persists the text where that is
desired.

Recording is best-effort: ``record_run`` never raises, so observability can
never break a user request.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.app.core.config import settings
from backend.app.database import db

_JSON_FIELDS = ("steps", "warnings", "extra")


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _decode(row: dict) -> dict:
    decoded = dict(row)
    for field in _JSON_FIELDS:
        decoded[field] = db.decode_json(decoded.get(field), [] if field != "extra" else {})
    for flag in ("used_local_llm", "used_cloud_llm", "cached"):
        if flag in decoded:
            decoded[flag] = bool(decoded[flag])
    return decoded


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = fraction * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return round(ordered[low] * (1 - weight) + ordered[high] * weight, 2)


def record_run(
    kind: str,
    *,
    status: str = "ok",
    mode: str | None = None,
    engine: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    used_local_llm: bool = False,
    used_cloud_llm: bool = False,
    cached: bool = False,
    text: str | None = None,
    duration_ms: float | None = None,
    steps: list[dict] | None = None,
    warnings: list[str] | None = None,
    error: str | None = None,
    prompt_version: str | None = None,
    extra: dict[str, Any] | None = None,
) -> str | None:
    """Persist a single run trace. Returns the trace id, or None when disabled."""
    if not settings.traces_enabled:
        return None
    try:
        row = {
            "kind": kind,
            "status": status,
            "mode": mode,
            "engine": engine,
            "provider": provider,
            "model": model,
            "used_local_llm": int(used_local_llm),
            "used_cloud_llm": int(used_cloud_llm),
            "cached": int(cached),
            "text_sha256": _fingerprint(text) if text is not None else None,
            "text_chars": len(text) if text is not None else None,
            "duration_ms": duration_ms,
            "prompt_version": prompt_version,
            "steps": json.dumps(steps or []),
            "warnings": json.dumps(warnings or []),
            "error": error,
            "extra": json.dumps(extra or {}),
            "created_at": db.utcnow(),
        }
        return db.insert("run_traces", row)
    except Exception:  # noqa: BLE001 - observability must never break a request
        return None


def recent_traces(
    kind: str | None = None,
    status: str | None = None,
    limit: int = 50,
) -> list[dict]:
    clauses: list[str] = []
    params: list[Any] = []
    if kind:
        clauses.append("kind = ?")
        params.append(kind)
    if status:
        clauses.append("status = ?")
        params.append(status)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, min(int(limit), 500)))
    rows = db.fetch_all(
        f"SELECT * FROM run_traces {where} ORDER BY created_at DESC, rowid DESC LIMIT ?",
        params,
    )
    return [_decode(row) for row in rows]


def get_trace(trace_id: str) -> dict | None:
    row = db.fetch_one("SELECT * FROM run_traces WHERE id = ?", (trace_id,))
    return _decode(row) if row else None


def trace_summary(window_days: int = 7) -> dict:
    since = (datetime.now(timezone.utc) - timedelta(days=max(1, int(window_days)))).isoformat()
    rows = db.fetch_all(
        "SELECT kind, status, engine, cached, used_cloud_llm, used_local_llm, duration_ms "
        "FROM run_traces WHERE created_at >= ?",
        (since,),
    )
    total = len(rows)
    by_kind: dict[str, int] = {}
    by_status: dict[str, int] = {}
    by_engine: dict[str, int] = {}
    latencies: list[float] = []
    latencies_by_kind: dict[str, list[float]] = {}
    cache_hits = 0
    cloud_runs = 0
    local_runs = 0
    for row in rows:
        by_kind[row["kind"]] = by_kind.get(row["kind"], 0) + 1
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
        engine = row["engine"] or "unknown"
        by_engine[engine] = by_engine.get(engine, 0) + 1
        if row["cached"]:
            cache_hits += 1
        if row["used_cloud_llm"]:
            cloud_runs += 1
        if row["used_local_llm"]:
            local_runs += 1
        if row["duration_ms"] is not None:
            value = float(row["duration_ms"])
            latencies.append(value)
            latencies_by_kind.setdefault(row["kind"], []).append(value)
    return {
        "window_days": max(1, int(window_days)),
        "total": total,
        "by_kind": by_kind,
        "by_status": by_status,
        "by_engine": by_engine,
        "cache_hit_rate": round(cache_hits / total, 4) if total else None,
        "cloud_runs": cloud_runs,
        "local_runs": local_runs,
        "latency_ms": {
            "p50": _percentile(latencies, 0.5),
            "p95": _percentile(latencies, 0.95),
        },
        "latency_by_kind": {
            kind: {"p50": _percentile(values, 0.5), "p95": _percentile(values, 0.95), "count": len(values)}
            for kind, values in latencies_by_kind.items()
        },
    }


def prune(keep_days: int = 30) -> int:
    """Delete traces older than ``keep_days``. Returns the number removed."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(keep_days)))).isoformat()
    with db.connect() as connection:
        cursor = connection.execute("DELETE FROM run_traces WHERE created_at < ?", (cutoff,))
        connection.commit()
        return cursor.rowcount
