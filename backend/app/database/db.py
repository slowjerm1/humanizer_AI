"""SQLite persistence layer."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.core.config import settings

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "") -> str:
    value = uuid.uuid4().hex[:16]
    return f"{prefix}{value}" if prefix else value


def connect(path: Path | None = None) -> sqlite3.Connection:
    database = path or settings.database_path
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db(path: Path | None = None) -> None:
    with connect(path) as connection:
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        connection.commit()


def execute(query: str, parameters: Iterable[Any] = (), path: Path | None = None) -> None:
    with connect(path) as connection:
        connection.execute(query, tuple(parameters))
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


def insert(table: str, values: dict[str, Any], path: Path | None = None) -> str:
    record_id = values.get("id") or new_id()
    values = {**values, "id": record_id}
    columns = ", ".join(values)
    placeholders = ", ".join("?" for _ in values)
    with connect(path) as connection:
        connection.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(values.values())
        )
        connection.commit()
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