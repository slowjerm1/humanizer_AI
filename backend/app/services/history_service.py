"""Persistence operations for sessions, reports and history."""

from __future__ import annotations

import json

from backend.app.database import db


def save_writing_session(
    *,
    mode: str,
    original_text: str,
    output_text: str,
    config: dict,
    changes: list[dict],
    warnings: list[str],
    duration_ms: float,
    document_id: str | None = None,
) -> str:
    session_id = db.new_id("ws_")
    now = db.utcnow()
    with db.connect() as connection:
        db.insert(
            "writing_sessions",
            {
                "id": session_id,
                "document_id": document_id,
                "mode": mode,
                "original_text": original_text,
                "output_text": output_text,
                "config": json.dumps(config),
                "changes": json.dumps(changes),
                "warnings": json.dumps(warnings),
                "duration_ms": duration_ms,
                "created_at": now,
            },
            connection=connection,
        )
        db.insert(
            "writing_configurations",
            {
                "id": db.new_id("wc_"),
                "session_id": session_id,
                "name": mode,
                "config": json.dumps(config),
                "created_at": now,
            },
            connection=connection,
        )
        connection.commit()
    return session_id


def save_detection_session(report: dict, report_path: str | None = None) -> str:
    session_id = db.new_id("ds_")
    with db.connect() as connection:
        db.insert(
            "detection_sessions",
            {
                "id": session_id,
                "report_id": report["report_id"],
                "score": report["score"],
                "category": report["category"],
                "confidence": report["uncertainty"]["confidence"],
                "model_version": report["model"]["version"],
                "text_excerpt": (report.get("sentences") or [{}])[0].get("text", "")[:500],
                "report_path": report_path,
                "report": json.dumps(report),
                "created_at": db.utcnow(),
            },
            connection=connection,
        )
        connection.executemany(
            "INSERT INTO sentence_analysis "
            "(detection_id, sentence_index, text, score, label, signals) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    session_id,
                    sentence["index"],
                    sentence["text"],
                    sentence["score"],
                    sentence["label"],
                    json.dumps({"score": sentence["score"]}),
                )
                for sentence in report.get("sentences", [])
            ],
        )
        connection.commit()
    return session_id


def save_comparison(original: str, revised: str, result: dict) -> str:
    return db.insert(
        "comparison_results",
        {
            "id": db.new_id("cmp_"),
            "original_text": original,
            "revised_text": revised,
            "result": json.dumps(result),
            "created_at": db.utcnow(),
        },
    )


def save_quality_report(report: dict, session_id: str | None = None) -> str:
    return db.insert(
        "quality_reports",
        {
            "id": db.new_id("qa_"),
            "session_id": session_id,
            "report": json.dumps(report),
            "created_at": db.utcnow(),
        },
    )


def save_accepted_pair(
    *,
    ai_text: str,
    human_text: str,
    mode: str,
    ai_probability_before: float | None = None,
    ai_probability_after: float | None = None,
    note: str = "",
) -> str:
    """Persist an accepted (AI draft -> human rewrite) pair for later training."""
    return db.insert(
        "accepted_pairs",
        {
            "id": db.new_id("ap_"),
            "mode": mode,
            "ai_text": ai_text,
            "human_text": human_text,
            "ai_probability_before": ai_probability_before,
            "ai_probability_after": ai_probability_after,
            "note": note,
            "created_at": db.utcnow(),
        },
    )


def accepted_pair_stats() -> dict:
    """Count stored accepted pairs, overall and per mode."""
    rows = db.fetch_all(
        "SELECT mode, COUNT(*) AS count FROM accepted_pairs GROUP BY mode"
    )
    by_mode = {row["mode"]: int(row["count"]) for row in rows}
    return {"total": sum(by_mode.values()), "by_mode": by_mode}


def list_accepted_pairs(limit: int = 50, offset: int = 0) -> list[dict]:
    limit = max(1, min(500, limit))
    rows = db.fetch_all(
        "SELECT id, mode, ai_probability_before, ai_probability_after, created_at, "
        "substr(ai_text, 1, 240) AS ai_excerpt, substr(human_text, 1, 240) AS human_excerpt "
        "FROM accepted_pairs ORDER BY created_at DESC LIMIT ? OFFSET ?",
        (limit, offset),
    )
    return rows


def get_detection_by_report_id(report_id: str) -> dict | None:
    row = db.fetch_one("SELECT * FROM detection_sessions WHERE report_id = ?", (report_id,))
    if not row:
        return None
    row["report"] = db.decode_json(row.get("report"), {})
    return row


def history_summary() -> dict:
    """Return row counts per history table in one pass over the index."""
    rows = db.fetch_all(
        "SELECT 'writing' AS kind, COUNT(*) AS count FROM writing_sessions "
        "UNION ALL SELECT 'detection', COUNT(*) FROM detection_sessions "
        "UNION ALL SELECT 'comparison', COUNT(*) FROM comparison_results "
        "UNION ALL SELECT 'documents', COUNT(*) FROM documents"
    )
    return {row["kind"]: int(row["count"]) for row in rows}


def list_history(kind: str = "all", limit: int = 50, offset: int = 0) -> dict[str, list[dict]]:
    limit = max(1, min(200, limit))
    result: dict[str, list[dict]] = {}
    if kind in {"all", "writing"}:
        result["writing"] = db.fetch_all(
            "SELECT id, mode, document_id, duration_ms, created_at, "
            "substr(original_text, 1, 240) AS original_excerpt, "
            "substr(output_text, 1, 240) AS output_excerpt "
            "FROM writing_sessions ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
    if kind in {"all", "detection"}:
        result["detection"] = db.fetch_all(
            "SELECT id, report_id, score, category, confidence, model_version, "
            "text_excerpt, created_at FROM detection_sessions "
            "ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
    if kind in {"all", "comparison"}:
        result["comparison"] = db.fetch_all(
            "SELECT id, created_at, substr(original_text, 1, 200) AS original_excerpt, "
            "substr(revised_text, 1, 200) AS revised_excerpt "
            "FROM comparison_results ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
    if kind in {"documents", "files"}:
        result["documents"] = db.fetch_all(
            "SELECT id, filename, format, size, created_at FROM documents "
            "ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
    return result


def get_writing_session(session_id: str) -> dict | None:
    row = db.fetch_one("SELECT * FROM writing_sessions WHERE id = ?", (session_id,))
    if row:
        row["config"] = db.decode_json(row.get("config"), {})
        row["changes"] = db.decode_json(row.get("changes"), [])
        row["warnings"] = db.decode_json(row.get("warnings"), [])
    return row


def delete_history(kind: str, record_id: str) -> bool:
    table = {
        "writing": "writing_sessions",
        "detection": "detection_sessions",
        "comparison": "comparison_results",
        "documents": "documents",
    }.get(kind)
    if not table:
        return False
    return db.delete(table, record_id)


def dashboard_counts() -> dict[str, int]:
    row = db.fetch_one(
        "SELECT "
        "(SELECT COUNT(*) FROM writing_sessions) AS writing_sessions, "
        "(SELECT COUNT(*) FROM detection_sessions) AS detection_sessions, "
        "(SELECT COUNT(*) FROM documents) AS documents, "
        "(SELECT COUNT(*) FROM comparison_results) AS comparisons"
    ) or {}
    return {key: int(row.get(key, 0)) for key in (
        "writing_sessions",
        "detection_sessions",
        "documents",
        "comparisons",
    )}


def save_custom_style(name: str, config: dict) -> str:
    existing = db.fetch_one("SELECT id FROM custom_styles WHERE name = ?", (name,))
    if existing:
        db.execute(
            "UPDATE custom_styles SET config = ?, created_at = ? WHERE name = ?",
            (json.dumps(config), db.utcnow(), name),
        )
        return str(existing["id"])
    return db.insert(
        "custom_styles",
        {
            "id": db.new_id("style_"),
            "name": name,
            "config": json.dumps(config),
            "created_at": db.utcnow(),
        },
    )


def list_custom_styles() -> list[dict]:
    rows = db.fetch_all("SELECT * FROM custom_styles ORDER BY created_at DESC")
    for row in rows:
        row["config"] = db.decode_json(row.get("config"), {})
    return rows


def delete_custom_style(style_id: str) -> bool:
    return db.delete("custom_styles", style_id)