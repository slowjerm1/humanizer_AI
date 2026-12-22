"""Document import, storage, processing and export service."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ai_engine.config import WritingConfig
from backend.app.core.config import settings
from backend.app.database import db
from backend.app.services import cache_service
from backend.app.services.model_service import get_engine
from document_processing.exporters import export_document
from document_processing.extractors import ExtractedDocument, extract_document
from document_processing.segmentation import segment_document

logger = logging.getLogger(__name__)


def _text_path(document_id: str) -> Path:
    return settings.storage_dir / "documents" / f"{document_id}.txt"


def _extract(data: bytes, filename: str, ocr: bool = False) -> ExtractedDocument:
    """Extract text, caching expensive PDF/DOCX/OCR work by content hash."""
    suffix = Path(filename).suffix.lower()
    use_cache = len(data) >= settings.cache_min_bytes or (ocr and suffix == ".pdf")
    if not use_cache:
        return extract_document(data, filename, ocr=ocr)
    digest = hashlib.sha256(data).hexdigest()
    key = cache_service.make_key(
        {"sha256": digest, "suffix": suffix, "ocr": ocr, "extractor": 1}
    )
    cached = cache_service.get("extraction", key)
    if isinstance(cached, dict) and {"text", "format", "metadata"} <= set(cached):
        return ExtractedDocument(
            text=cached["text"],
            filename=filename,
            format=cached["format"],
            metadata=cached["metadata"],
        )
    extracted = extract_document(data, filename, ocr=ocr)
    cache_service.set(
        "extraction",
        key,
        {"text": extracted.text, "format": extracted.format, "metadata": extracted.metadata},
    )
    return extracted


def _check_size(data: bytes) -> None:
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise ValueError(f"File exceeds the {settings.max_upload_mb} MB upload limit")


def extract_only(data: bytes, filename: str, ocr: bool = False) -> dict:
    """Return a file's text without saving it to the library or the cache."""
    _check_size(data)
    extracted = extract_document(data, filename, ocr=ocr)
    if not extracted.text.strip():
        raise ValueError(f"No text was found in {filename}.")
    return {
        "filename": filename,
        "format": extracted.format,
        "text": extracted.text,
        "word_count": len(extracted.text.split()),
        "metadata": extracted.metadata,
    }


def upload(data: bytes, filename: str, mime: str | None = None, ocr: bool = False) -> dict:
    _check_size(data)
    extracted = _extract(data, filename, ocr=ocr)
    document_id = db.new_id("doc_")
    path = _text_path(document_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(extracted.text, encoding="utf-8")
    db.insert(
        "documents",
        {
            "id": document_id,
            "filename": filename,
            "mime": mime,
            "size": len(data),
            "format": extracted.format,
            "text_path": str(path),
            "created_at": db.utcnow(),
            "metadata": json.dumps(extracted.metadata),
        },
    )
    if settings.retrieval_auto_index:
        _index_for_retrieval(document_id, extracted.text, filename)
    return get_document(document_id) or {}


def _index_for_retrieval(document_id: str, text: str, filename: str) -> None:
    """Build the retrieval passages for a document. Best-effort by design."""
    try:
        from backend.app.services import retrieval_service

        retrieval_service.index_document(document_id, text, filename)
    except Exception as exc:  # noqa: BLE001 - search is an add-on, not a requirement
        logger.warning("Retrieval indexing failed for %s: %s", document_id, exc)


def get_document(document_id: str) -> dict | None:
    row = db.fetch_one("SELECT * FROM documents WHERE id = ?", (document_id,))
    if not row:
        return None
    path = Path(row["text_path"])
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    row["metadata"] = db.decode_json(row.get("metadata"), {})
    row["text"] = text
    row["word_count"] = len(text.split())
    row["sections"] = [
        {
            "index": section.index,
            "heading": section.heading,
            "word_count": len(section.text.split()),
        }
        for section in segment_document(text)
    ]
    return row


def _batch_workers(file_count: int) -> int:
    """Bound concurrency to available CPUs; never oversubscribe a small batch."""
    configured = settings.batch_workers
    if configured > 0:
        return min(configured, file_count)
    return max(1, min(file_count, os.cpu_count() or 1, 4))


def _batch_item(
    data: bytes,
    filename: str,
    mime: str | None,
    operation: str,
    config: WritingConfig | None,
    ocr: bool,
) -> dict:
    """Process one file, converting any failure into a per-file error result."""
    try:
        document = upload(data, filename, mime, ocr=ocr)
        item = {
            "filename": filename,
            "status": "ok",
            "document_id": document["id"],
            "word_count": document["word_count"],
        }
        if operation == "rewrite":
            rewritten = rewrite_document(document["id"], config)
            item["text"] = rewritten["text"]
            item["sections_processed"] = rewritten["sections_processed"]
        return item
    except Exception as exc:  # noqa: BLE001 - batch isolation is intentional
        return {"filename": filename, "status": "error", "error": str(exc)}


def batch_upload(
    files: list[tuple[bytes, str, str | None]],
    operation: str = "extract",
    config: WritingConfig | None = None,
    ocr: bool = False,
) -> list[dict]:
    """Process several documents independently, isolating per-file errors.

    Files are independent, so extraction and rewriting run on a small bounded
    thread pool (document parsing and the writing engine release the GIL while
    doing I/O and regex work). Results keep the input order, and one bad file
    still never fails the batch.
    """
    if not files:
        return []
    workers = _batch_workers(len(files))
    if workers == 1:
        return [_batch_item(data, name, mime, operation, config, ocr) for data, name, mime in files]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="batch") as pool:
        futures = [
            pool.submit(_batch_item, data, name, mime, operation, config, ocr)
            for data, name, mime in files
        ]
        return [future.result() for future in futures]


def list_documents(limit: int = 50, offset: int = 0) -> list[dict]:
    rows = db.fetch_all(
        "SELECT id, filename, format, size, created_at FROM documents "
        "ORDER BY created_at DESC LIMIT ? OFFSET ?",
        (max(1, min(200, limit)), offset),
    )
    return rows


def delete_document(document_id: str) -> bool:
    row = db.fetch_one("SELECT text_path FROM documents WHERE id = ?", (document_id,))
    if row and row.get("text_path"):
        Path(row["text_path"]).unlink(missing_ok=True)
    from backend.app.services import retrieval_service

    retrieval_service.delete_document_chunks(document_id)
    return db.delete("documents", document_id)


def export(document_id: str, format: str) -> Path:
    document = get_document(document_id)
    if not document:
        raise FileNotFoundError("Document not found")
    destination = settings.storage_dir / "documents" / f"{document_id}.{format}"
    return export_document(document["text"], destination, format, title=document["filename"])


def rewrite_document(document_id: str, config: WritingConfig | None = None) -> dict:
    document = get_document(document_id)
    if not document:
        raise FileNotFoundError("Document not found")
    config = config or WritingConfig()
    engine = get_engine()
    sections = segment_document(document["text"])
    output_sections = []
    for section in sections:
        result = engine.process(section.text, config)
        output_sections.append(result.text)
    output = "\n\n".join(output_sections)
    output_path = settings.storage_dir / "documents" / f"{document_id}_rewritten.txt"
    output_path.write_text(output, encoding="utf-8")
    return {
        "document_id": document_id,
        "mode": config.mode.value,
        "text": output,
        "output_path": str(output_path),
        "sections_processed": len(sections),
    }