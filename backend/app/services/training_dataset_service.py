"""Persistent local datasets for detector training and Ollama fine-tuning exports."""

from __future__ import annotations

import csv
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.core.config import settings


def dataset_path() -> Path:
    path = settings.data_dir / "training" / "examples.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _read() -> list[dict[str, Any]]:
    path = dataset_path()
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _write(rows: list[dict[str, Any]]) -> None:
    path = dataset_path()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def normalise_label(label: str) -> str:
    value = label.strip().lower().replace("_", "-")
    if value in {"human", "human-written", "real", "0"}:
        return "human"
    if value in {"ai", "ai-generated", "machine", "machine-generated", "1", "mgt"}:
        return "ai"
    raise ValueError("Label must be human or ai.")


def add_example(
    text: str,
    label: str,
    input_text: str = "",
    target_text: str = "",
    source: str = "manual",
) -> dict[str, Any]:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Example text cannot be empty.")
    record = {
        "id": str(uuid.uuid4()),
        "text": cleaned,
        "label": normalise_label(label),
        "input": input_text.strip(),
        "output": target_text.strip(),
        "source": source,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    rows = _read()
    rows.append(record)
    _write(rows)
    return record


def import_csv(content: str, text_column: str = "text", label_column: str = "label",
               input_column: str = "input", output_column: str = "output") -> dict[str, int]:
    reader = csv.DictReader(io.StringIO(content))
    fields = set(reader.fieldnames or [])
    if text_column not in fields or label_column not in fields:
        raise ValueError(f"CSV must contain '{text_column}' and '{label_column}' columns.")
    existing = _read()
    imported: list[dict[str, Any]] = []
    skipped = 0
    for row in reader:
        text = (row.get(text_column) or "").strip()
        label = (row.get(label_column) or "").strip()
        if not text or not label:
            skipped += 1
            continue
        try:
            normalised = normalise_label(label)
        except ValueError:
            skipped += 1
            continue
        imported.append({
            "id": str(uuid.uuid4()),
            "text": text,
            "label": normalised,
            "input": (row.get(input_column) or "").strip() if input_column in fields else "",
            "output": (row.get(output_column) or "").strip() if output_column in fields else "",
            "source": "csv-import",
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
    if imported:
        _write(existing + imported)
    return {"added": len(imported), "skipped": skipped}


def list_examples(limit: int = 20) -> list[dict[str, Any]]:
    return list(reversed(_read()))[:max(1, min(limit, 100))]


def stats() -> dict[str, Any]:
    rows = _read()
    human = sum(row.get("label") == "human" for row in rows)
    ai = sum(row.get("label") == "ai" for row in rows)
    pairs = sum(bool(row.get("input") and row.get("output")) for row in rows)
    return {
        "total": len(rows), "human": human, "ai": ai, "paired": pairs,
        "detector_ready": human >= 10 and ai >= 10,
        "ollama_export_ready": pairs > 0,
    }


def detector_csv() -> Path:
    rows = _read()
    path = dataset_path().with_name("detector_training.csv")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows({"text": row["text"], "label": row["label"]} for row in rows)
    return path


def export_chat_jsonl() -> Path:
    rows = _read()
    path = dataset_path().with_name("ollama_finetune.jsonl")
    examples = [row for row in rows if row.get("input") and row.get("output")]
    with path.open("w", encoding="utf-8") as handle:
        for row in examples:
            payload = {
                "messages": [
                    {"role": "user", "content": row["input"]},
                    {"role": "assistant", "content": row["output"]},
                ]
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return path
