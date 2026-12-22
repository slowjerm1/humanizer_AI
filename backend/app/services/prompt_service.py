"""Versioned prompt registry.

Every mode's rewrite instruction is stored here, versioned, so a prompt change
is a data change that can be inspected and rolled back rather than a code
deploy. The first read seeds the registry from the instructions compiled into
the codebase; after that the database is the source of truth, and the writer
records the version it used in the run trace.
"""

from __future__ import annotations

from typing import Any

from ai_engine.adapters.ollama import MODE_INSTRUCTIONS
from backend.app.database import db

DEFAULT_PROMPT_NAME = "rewrite.default"
DEFAULT_INSTRUCTION = (
    "Rewrite the text to improve clarity and naturalness while preserving meaning."
)


def _built_in_prompts() -> dict[str, str]:
    """The prompt name -> content pairs compiled into the codebase."""
    prompts = {DEFAULT_PROMPT_NAME: DEFAULT_INSTRUCTION}
    for mode, instruction in MODE_INSTRUCTIONS.items():
        prompts[mode.value] = instruction
    return prompts


def ensure_defaults() -> int:
    """Seed version 1 of every built-in prompt. Idempotent; returns rows added."""
    added = 0
    with db.connect() as connection:
        for name, content in _built_in_prompts().items():
            existing = connection.execute(
                "SELECT COUNT(*) FROM prompts WHERE name = ?", (name,)
            ).fetchone()
            if existing and existing[0]:
                continue
            connection.execute(
                "INSERT INTO prompts (id, name, version, content, notes, active, created_at)"
                " VALUES (?, ?, 1, ?, 'built-in default', 1, ?)",
                (db.new_id(), name, content, db.utcnow()),
            )
            added += 1
        connection.commit()
    return added


def _summary(row: dict) -> dict[str, Any]:
    return {
        "version": row["version"],
        "active": bool(row["active"]),
        "notes": row["notes"],
        "created_at": row["created_at"],
        "characters": row.get("characters"),
    }


def list_prompts() -> list[dict]:
    """Every registered prompt with its versions, newest first."""
    ensure_defaults()
    rows = db.fetch_all(
        "SELECT name, version, active, notes, created_at, LENGTH(content) AS characters"
        " FROM prompts ORDER BY name, version DESC"
    )
    grouped: dict[str, dict] = {}
    for row in rows:
        entry = grouped.setdefault(
            row["name"], {"name": row["name"], "versions": [], "active_version": None}
        )
        entry["versions"].append(_summary(row))
        if row["active"]:
            entry["active_version"] = row["version"]
    return list(grouped.values())


def get_prompt(name: str, version: int | None = None) -> dict | None:
    """Return one prompt (the active version unless a version is given)."""
    ensure_defaults()
    if version is None:
        row = db.fetch_one("SELECT * FROM prompts WHERE name = ? AND active = 1", (name,))
    else:
        row = db.fetch_one(
            "SELECT * FROM prompts WHERE name = ? AND version = ?", (name, version)
        )
    if row is None:
        return None
    row["active"] = bool(row["active"])
    return row


def create_version(name: str, content: str, notes: str = "") -> dict:
    """Add a new active version of a prompt, deactivating the previous one."""
    content = (content or "").strip()
    if not content:
        raise ValueError("Prompt content must not be empty.")
    name = (name or "").strip()
    if not name:
        raise ValueError("A prompt name is required.")
    ensure_defaults()
    with db.connect() as connection:
        row = connection.execute(
            "SELECT COALESCE(MAX(version), 0) FROM prompts WHERE name = ?", (name,)
        ).fetchone()
        version = int(row[0]) + 1
        connection.execute("UPDATE prompts SET active = 0 WHERE name = ?", (name,))
        connection.execute(
            "INSERT INTO prompts (id, name, version, content, notes, active, created_at)"
            " VALUES (?, ?, ?, ?, ?, 1, ?)",
            (db.new_id(), name, version, content, notes, db.utcnow()),
        )
        connection.commit()
    return {"name": name, "version": version, "active": True, "notes": notes}


def activate(name: str, version: int) -> dict:
    """Roll forward or back to a specific stored version."""
    ensure_defaults()
    with db.connect() as connection:
        row = connection.execute(
            "SELECT 1 FROM prompts WHERE name = ? AND version = ?", (name, version)
        ).fetchone()
        if row is None:
            raise KeyError(f"No prompt {name!r} at version {version}")
        connection.execute("UPDATE prompts SET active = 0 WHERE name = ?", (name,))
        connection.execute(
            "UPDATE prompts SET active = 1 WHERE name = ? AND version = ?", (name, version)
        )
        connection.commit()
    return {"name": name, "version": version, "active": True}


def instruction_for(mode_value: str | None) -> tuple[str | None, str | None]:
    """The active instruction for a writing mode, with its version.

    Returns ``(None, None)`` when the registry has nothing for the mode, so the
    caller falls back to the instruction compiled into the adapter.
    """
    prompt = get_prompt(mode_value) if mode_value else None
    if prompt is None:
        prompt = get_prompt(DEFAULT_PROMPT_NAME)
    if prompt is None:
        return None, None
    return prompt["content"], f"{prompt['name']}@v{prompt['version']}"


def active_versions() -> dict[str, int]:
    ensure_defaults()
    rows = db.fetch_all("SELECT name, version FROM prompts WHERE active = 1")
    return {row["name"]: row["version"] for row in rows}
