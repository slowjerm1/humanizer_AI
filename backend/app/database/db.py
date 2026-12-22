"""SQLite persistence layer.

SQLite stores metadata and indexes; large text/report payloads live on the
local filesystem. Connections are reused per thread and tuned for a local
single-user workload (WAL, memory temp store, bounded page cache).
"""

from __future__ import annotations

import atexit
import contextlib
import json
import sqlite3
import threading
import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.core.config import settings

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_local = threading.local()


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "") -> str:
    value = uuid.uuid4().hex[:16]
    return f"{prefix}{value}" if prefix else value


def _database_path(path: Path | None = None) -> Path:
    return (path or settings.database_path).expanduser()


def _configure(connection: sqlite3.Connection) -> None:
    """Apply per-connection pragmas. Safe to call on every new connection."""
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    connection.execute("PRAGMA temp_store = MEMORY")
    connection.execute(f"PRAGMA cache_size = -{max(2, settings.sqlite_cache_mb) * 1024}")
    connection.execute("PRAGMA synchronous = NORMAL")
    # mmap is an optimisation; some platforms/filesystems do not support it.
    with contextlib.suppress(sqlite3.DatabaseError):
        connection.execute("PRAGMA mmap_size = 268435456")
    # A read-only or locked database can still serve reads.
    with contextlib.suppress(sqlite3.DatabaseError):
        mode = connection.execute("PRAGMA journal_mode").fetchone()
        if not mode or str(mode[0]).lower() != "wal":
            connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA wal_autocheckpoint = 1000")


def connect(path: Path | None = None) -> sqlite3.Connection:
    """Return a thread-local connection, creating and tuning it on first use."""
    database = _database_path(path)
    key = str(database.resolve())
    connections: dict[str, sqlite3.Connection] = getattr(_local, "connections", {})
    connection = connections.get(key)
    if connection is not None:
        return connection
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database, timeout=30.0, cached_statements=256)
    connection.row_factory = sqlite3.Row
    _configure(connection)
    connections[key] = connection
    _local.connections = connections
    return connection


def close_connections() -> None:
    """Close connections owned by the current thread."""
    connections: dict[str, sqlite3.Connection] = getattr(_local, "connections", {})
    for connection in connections.values():
        with contextlib.suppress(sqlite3.DatabaseError):
            connection.execute("PRAGMA optimize")
        with contextlib.suppress(sqlite3.DatabaseError):
            connection.close()
    _local.connections = {}


# Columns added after the first release. `CREATE TABLE IF NOT EXISTS` leaves an
# existing table untouched, so an upgrade needs an explicit ALTER for each one.
_ADDED_COLUMNS: dict[str, dict[str, str]] = {
    "model_versions": {
        "stage": "TEXT NOT NULL DEFAULT 'production'",
        "is_active": "INTEGER NOT NULL DEFAULT 0",
        "artifact_hash": "TEXT",
        "notes": "TEXT NOT NULL DEFAULT ''",
    },
}


def _ensure_columns(connection: sqlite3.Connection) -> None:
    """Add any columns missing from an existing table (idempotent migration)."""
    for table, columns in _ADDED_COLUMNS.items():
        existing = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
        if not existing:
            continue  # the table does not exist yet; schema.sql creates it whole
        for name, ddl in columns.items():
            if name not in existing:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def init_db(path: Path | None = None) -> None:
    with connect(path) as connection:
        # Patch existing tables *before* the schema script runs: schema.sql ends
        # with ``CREATE INDEX ... ON <table>(<new column>)`` statements, and an
        # index on a column that an older table is still missing makes the whole
        # script fail. On a fresh database there is nothing to patch.
        _ensure_columns(connection)
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        connection.commit()
        connection.execute("PRAGMA optimize")


def optimize(path: Path | None = None) -> dict:
    """Refresh query-planner statistics and checkpoint the WAL."""
    with connect(path) as connection:
        connection.execute("PRAGMA optimize")
        try:
            row = connection.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
            checkpoint = tuple(row) if row else ()
        except sqlite3.DatabaseError:
            checkpoint = ()
    return {"optimized": True, "wal_checkpoint": checkpoint}


def database_stats(path: Path | None = None) -> dict:
    database = _database_path(path)
    with connect(path) as connection:
        page_count = int(connection.execute("PRAGMA page_count").fetchone()[0])
        page_size = int(connection.execute("PRAGMA page_size").fetchone()[0])
        free_pages = int(connection.execute("PRAGMA freelist_count").fetchone()[0])
        journal_mode = str(connection.execute("PRAGMA journal_mode").fetchone()[0])
        cache_pages = int(connection.execute("PRAGMA cache_size").fetchone()[0])
    return {
        "path": str(database),
        "size_bytes": database.stat().st_size if database.exists() else 0,
        "page_count": page_count,
        "page_size": page_size,
        "free_pages": free_pages,
        "journal_mode": journal_mode,
        "cache_pages": cache_pages,
    }


def execute(query: str, parameters: Iterable[Any] = (), path: Path | None = None) -> None:
    with connect(path) as connection:
        connection.execute(query, tuple(parameters))
        connection.commit()


def execute_many(
    query: str, parameters: Sequence[Sequence[Any]], path: Path | None = None
) -> None:
    """Execute one statement for many rows in a single transaction."""
    if not parameters:
        return
    with connect(path) as connection:
        connection.executemany(query, [tuple(item) for item in parameters])
        connection.commit()


def fetch_one(query: str, parameters: Iterable[Any] = (), path: Path | None = None) -> dict | None:
    with connect(path) as connection:
        row = connection.execute(query, tuple(parameters)).fetchone()
        return dict(row) if row else None


def fetch_all(
    query: str, parameters: Iterable[Any] = (), path: Path | None = None
) -> list[dict]:
    with connect(path) as connection:
        rows = connection.execute(query, tuple(parameters)).fetchall()
        return [dict(row) for row in rows]


def insert(
    table: str,
    values: dict[str, Any],
    path: Path | None = None,
    connection: sqlite3.Connection | None = None,
) -> str:
    record_id = values.get("id") or new_id()
    values = {**values, "id": record_id}
    columns = ", ".join(values)
    placeholders = ", ".join("?" for _ in values)
    statement = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
    if connection is not None:
        connection.execute(statement, tuple(values.values()))
        return record_id
    with connect(path) as owned:
        owned.execute(statement, tuple(values.values()))
        owned.commit()
    return record_id


def delete(table: str, record_id: str, path: Path | None = None) -> bool:
    with connect(path) as connection:
        cursor = connection.execute(f"DELETE FROM {table} WHERE id = ?", (record_id,))
        connection.commit()
        return cursor.rowcount > 0


def log(level: str, message: str, context: dict | None = None) -> None:
    execute(
        "INSERT INTO system_logs (level, message, context, created_at) VALUES (?, ?, ?, ?)",
        (level, message, json.dumps(context or {}), utcnow()),
    )


def decode_json(value: str | None, default: Any = None) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


atexit.register(close_connections)
