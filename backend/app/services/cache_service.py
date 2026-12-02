"""Local content-addressed cache.

Payloads are JSON files on local disk; SQLite holds only the index, size and
access metadata. This keeps the database small while making repeated
analysis of identical content cheap. Entries expire by TTL and are pruned
least-recently-used first when configured limits are exceeded.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from backend.app.core.config import settings
from backend.app.database import db

_NAMESPACE_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


def cache_dir() -> Path:
    return settings.storage_dir / "cache"


def make_key(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _safe_namespace(namespace: str) -> str:
    if not _NAMESPACE_RE.match(namespace):
        raise ValueError(f"Invalid cache namespace: {namespace!r}")
    return namespace


def _path_for(namespace: str, key: str) -> Path:
    return cache_dir() / namespace / key[:2] / f"{key}.json"


def _remove_file(path: str | Path) -> None:
    with contextlib.suppress(OSError):
        Path(path).unlink(missing_ok=True)


def _expired(created_at: int) -> bool:
    ttl = settings.cache_ttl_seconds
    return ttl > 0 and (int(time.time()) - int(created_at)) > ttl


def get(namespace: str, key: str) -> Any | None:
    """Return a cached payload, or ``None`` on miss/expiry/corruption."""
    if not settings.cache_enabled:
        return None
    namespace = _safe_namespace(namespace)
    row = db.fetch_one(
        "SELECT path, created_at FROM cache_entries WHERE namespace = ? AND cache_key = ?",
        (namespace, key),
    )
    if not row:
        return None
    if _expired(row["created_at"]):
        _remove_file(row["path"])
        db.execute(
            "DELETE FROM cache_entries WHERE namespace = ? AND cache_key = ?",
            (namespace, key),
        )
        return None
    try:
        payload = json.loads(Path(row["path"]).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        db.execute(
            "DELETE FROM cache_entries WHERE namespace = ? AND cache_key = ?",
            (namespace, key),
        )
        return None
    db.execute(
        "UPDATE cache_entries SET hit_count = hit_count + 1, last_accessed_at = ? "
        "WHERE namespace = ? AND cache_key = ?",
        (int(time.time()), namespace, key),
    )
    return payload


def set(namespace: str, key: str, payload: Any) -> bool:
    """Store a JSON-serialisable payload and update the SQLite index."""
    if not settings.cache_enabled:
        return False
    namespace = _safe_namespace(namespace)
    path = _path_for(namespace, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(path)
    except OSError:
        _remove_file(temporary)
        return False
    now = int(time.time())
    size = path.stat().st_size
    db.execute(
        "INSERT INTO cache_entries "
        "(namespace, cache_key, path, size, created_at, last_accessed_at, hit_count) "
        "VALUES (?, ?, ?, ?, ?, ?, 0) "
        "ON CONFLICT(namespace, cache_key) DO UPDATE SET "
        "path = excluded.path, size = excluded.size, created_at = excluded.created_at, "
        "last_accessed_at = excluded.last_accessed_at, hit_count = 0",
        (namespace, key, str(path), size, now, now),
    )
    prune()
    return True


def prune() -> int:
    """Evict least-recently-used entries until configured limits are met."""
    max_entries = settings.cache_max_entries
    max_bytes = max(0, settings.cache_max_mb) * 1024 * 1024
    totals = db.fetch_one(
        "SELECT COUNT(*) AS entries, COALESCE(SUM(size), 0) AS bytes FROM cache_entries"
    ) or {"entries": 0, "bytes": 0}
    count = int(totals["entries"])
    size = int(totals["bytes"])
    if (max_entries <= 0 or count <= max_entries) and (max_bytes <= 0 or size <= max_bytes):
        return 0
    rows = db.fetch_all(
        "SELECT namespace, cache_key, path, size FROM cache_entries "
        "ORDER BY last_accessed_at ASC, created_at ASC"
    )
    removed = 0
    for row in rows:
        if (max_entries <= 0 or count <= max_entries) and (
            max_bytes <= 0 or size <= max_bytes
        ):
            break
        _remove_file(row["path"])
        db.execute(
            "DELETE FROM cache_entries WHERE namespace = ? AND cache_key = ?",
            (row["namespace"], row["cache_key"]),
        )
        count -= 1
        size -= int(row["size"])
        removed += 1
    return removed


def clear(namespace: str | None = None) -> int:
    """Remove cached payloads, optionally restricted to one namespace."""
    if namespace is not None:
        namespace = _safe_namespace(namespace)
        rows = db.fetch_all(
            "SELECT path FROM cache_entries WHERE namespace = ?", (namespace,)
        )
        db.execute("DELETE FROM cache_entries WHERE namespace = ?", (namespace,))
    else:
        rows = db.fetch_all("SELECT path FROM cache_entries")
        db.execute("DELETE FROM cache_entries")
    for row in rows:
        _remove_file(row["path"])
    return len(rows)


def stats() -> dict:
    rows = db.fetch_all(
        "SELECT namespace, COUNT(*) AS entries, COALESCE(SUM(size), 0) AS bytes, "
        "COALESCE(SUM(hit_count), 0) AS hits FROM cache_entries GROUP BY namespace "
        "ORDER BY namespace"
    )
    namespaces = {
        row["namespace"]: {
            "entries": int(row["entries"]),
            "bytes": int(row["bytes"]),
            "hits": int(row["hits"]),
        }
        for row in rows
    }
    return {
        "enabled": settings.cache_enabled,
        "directory": str(cache_dir()),
        "entries": sum(item["entries"] for item in namespaces.values()),
        "bytes": sum(item["bytes"] for item in namespaces.values()),
        "hits": sum(item["hits"] for item in namespaces.values()),
        "ttl_seconds": settings.cache_ttl_seconds,
        "max_entries": settings.cache_max_entries,
        "max_mb": settings.cache_max_mb,
        "namespaces": namespaces,
    }
