"""Hybrid retrieval over the local document library.

Uploaded documents are split into overlapping passages. Each passage is stored
with its character span and an embedding, so a search can return a *grounded*
answer: the passage text, the document it came from, and the exact offsets it
occupies.

Retrieval fuses two independent rankings -

* a lexical BM25 score over content words (exact terminology, rare names), and
* a dense cosine score over the passage embeddings (paraphrase, related wording)

- with Reciprocal Rank Fusion, then reranks the fused head with features the
vector and the term counts miss separately: query-term coverage, an exact-phrase
bonus and a heading match. Fusing before reranking keeps both signals honest:
neither a single rare keyword nor a vaguely similar vector can carry a result on
its own.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any

from ai_engine import embeddings
from ai_engine.textutils import FUNCTION_WORDS, word_spans, words
from backend.app.database import db
from document_processing.segmentation import is_heading, split_paragraphs

TARGET_WORDS = 180
OVERLAP_WORDS = 40
RRF_K = 60
SNIPPET_WIDTH = 280


def _terms(text: str) -> list[str]:
    return [word for word in (token.lower() for token in words(text)) if len(word) > 1 and word not in FUNCTION_WORDS]


def _chunks(text: str) -> list[dict[str, Any]]:
    """Split a document into overlapping passages, keeping character offsets."""
    chunks: list[dict[str, Any]] = []
    cursor = 0
    heading: str | None = None
    for paragraph in split_paragraphs(text):
        if is_heading(paragraph):
            heading = paragraph.strip().lstrip("#").strip()
            continue
        start = text.find(paragraph, cursor)
        if start < 0:
            start = cursor
        cursor = start + len(paragraph)
        spans = word_spans(paragraph)
        if not spans:
            continue
        step = max(1, TARGET_WORDS - OVERLAP_WORDS)
        for begin in range(0, len(spans), step):
            window = spans[begin : begin + TARGET_WORDS]
            body = paragraph[window[0].start : window[-1].end].strip()
            if not body:
                continue
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "heading": heading,
                    "text": body,
                    "start_offset": start + window[0].start,
                    "end_offset": start + window[-1].end,
                    "word_count": len(window),
                }
            )
            if len(window) < TARGET_WORDS:
                break
    return chunks


def _embed_input(chunk: dict[str, Any]) -> str:
    heading = chunk.get("heading")
    return f"{heading}\n{chunk['text']}" if heading else chunk["text"]


def index_document(document_id: str, text: str, filename: str | None = None) -> dict:
    """(Re)build the passage index for one document. Idempotent."""
    chunks = _chunks(text)
    backend = embeddings.backend_name()
    vectors = embeddings.embed_texts([_embed_input(chunk) for chunk in chunks])
    with db.connect() as connection:
        connection.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
        for chunk, vector in zip(chunks, vectors, strict=True):
            connection.execute(
                "INSERT INTO document_chunks (id, document_id, chunk_index, heading, text,"
                " start_offset, end_offset, word_count, embedding, embedding_model, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    db.new_id(),
                    document_id,
                    chunk["chunk_index"],
                    chunk["heading"],
                    chunk["text"],
                    chunk["start_offset"],
                    chunk["end_offset"],
                    chunk["word_count"],
                    json.dumps(vector),
                    backend,
                    db.utcnow(),
                ),
            )
        connection.commit()
    return {
        "document_id": document_id,
        "filename": filename,
        "chunks": len(chunks),
        "backend": backend,
    }


def delete_document_chunks(document_id: str) -> int:
    row = db.fetch_one(
        "SELECT COUNT(*) AS n FROM document_chunks WHERE document_id = ?", (document_id,)
    )
    db.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
    return int(row["n"]) if row else 0


def reindex_all() -> dict:
    """Rebuild the index for every stored document."""
    from backend.app.services import document_service

    documents = db.fetch_all("SELECT id FROM documents")
    chunks = 0
    indexed = 0
    for row in documents:
        document = document_service.get_document(row["id"])
        if not document:
            continue
        result = index_document(document["id"], document.get("text") or "", document.get("filename"))
        chunks += result["chunks"]
        indexed += 1
    return {"documents": indexed, "chunks": chunks, "backend": embeddings.backend_name()}


def _load_chunks(document_ids: list[str] | None) -> list[dict]:
    if document_ids:
        placeholders = ", ".join("?" for _ in document_ids)
        return db.fetch_all(
            f"SELECT * FROM document_chunks WHERE document_id IN ({placeholders})",
            tuple(document_ids),
        )
    return db.fetch_all("SELECT * FROM document_chunks")


def _bm25(query_terms: list[str], documents: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    count = len(documents)
    if count == 0:
        return []
    lengths = [len(document) for document in documents]
    average = sum(lengths) / count or 1.0
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(set(document))
    scores: list[float] = []
    for document, length in zip(documents, lengths, strict=True):
        term_frequency = Counter(document)
        score = 0.0
        for term in query_terms:
            frequency = term_frequency.get(term, 0)
            if not frequency:
                continue
            df = document_frequency[term]
            idf = math.log(1.0 + (count - df + 0.5) / (df + 0.5))
            denominator = frequency + k1 * (1.0 - b + b * length / average)
            score += idf * frequency * (k1 + 1.0) / denominator
        scores.append(score)
    return scores


def _ranks(scores: list[float]) -> list[int]:
    """Indices ordered by descending score, ties broken by original order."""
    return [index for index, _ in sorted(enumerate(scores), key=lambda pair: (-pair[1], pair[0]))]


def _rrf(rankings: list[list[int]]) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (RRF_K + position)
    return fused


def _snippet(text: str, query_terms: list[str]) -> str:
    lower = text.lower()
    position = -1
    for term in query_terms:
        found = lower.find(term)
        if found != -1 and (position == -1 or found < position):
            position = found
    if position == -1:
        return text[:SNIPPET_WIDTH].strip() + ("…" if len(text) > SNIPPET_WIDTH else "")
    start = max(0, position - SNIPPET_WIDTH // 3)
    end = min(len(text), start + SNIPPET_WIDTH)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def search(query: str, limit: int = 8, document_ids: list[str] | None = None) -> dict:
    """Return the passages that best answer ``query``, with citations."""
    query = (query or "").strip()
    if not query:
        raise ValueError("A search query is required.")
    limit = max(1, min(50, int(limit)))
    rows = _load_chunks(document_ids)
    if not rows:
        return {
            "query": query,
            "results": [],
            "count": 0,
            "backend": embeddings.backend_name(),
            "notes": ["The library has no indexed passages yet. Upload a document or run reindex."],
        }

    filenames = {
        document["id"]: document["filename"]
        for document in db.fetch_all("SELECT id, filename FROM documents")
    }
    query_terms = _terms(query)
    bodies = [_embed_input(row) for row in rows]

    lexical = _bm25(query_terms, [_terms(body) for body in bodies])

    backend = embeddings.backend_name()
    dense: dict[int, float] = {}
    vectors: list[list[float] | None] = [None] * len(rows)
    if any(row["embedding_model"] == backend for row in rows):
        query_vector = embeddings.embed_texts([query])[0]
        for index, row in enumerate(rows):
            if row["embedding_model"] != backend:
                continue
            vector = db.decode_json(row.get("embedding"), []) or []
            vectors[index] = vector
            dense[index] = embeddings.cosine(query_vector, vector)

    rankings = [_ranks(lexical)]
    if dense:
        dense_scores = [dense.get(index, 0.0) for index in range(len(rows))]
        rankings.append(_ranks(dense_scores))
    fused = _rrf(rankings)

    head = sorted(fused, key=lambda index: (-fused[index], index))[: max(limit * 4, 20)]

    query_set = set(query_terms)
    phrase = query.lower()
    scored: list[tuple[float, int]] = []
    for index in head:
        row = rows[index]
        body = bodies[index]
        body_lower = body.lower()
        coverage = (
            sum(1 for term in query_set if term in body_lower) / len(query_set)
            if query_set
            else 0.0
        )
        phrase_bonus = 1.0 if len(phrase) > 8 and phrase in body_lower else 0.0
        heading = (row.get("heading") or "").lower()
        heading_bonus = (
            1.0 if heading and any(term in heading for term in query_set) else 0.0
        )
        dense_score = max(0.0, dense.get(index, 0.0))
        rerank = 0.45 * coverage + 0.20 * phrase_bonus + 0.10 * heading_bonus + 0.25 * dense_score
        scored.append((rerank, index))

    scored.sort(key=lambda pair: (-pair[0], pair[1]))

    results: list[dict] = []
    for rerank, index in scored[:limit]:
        row = rows[index]
        filename = filenames.get(row["document_id"], row["document_id"])
        citation = f"{filename} · passage {int(row['chunk_index']) + 1}"
        if row.get("heading"):
            citation += f" · {row['heading']}"
        results.append(
            {
                "document_id": row["document_id"],
                "filename": filename,
                "chunk_index": int(row["chunk_index"]),
                "heading": row.get("heading"),
                "score": round(rerank, 4),
                "lexical": round(lexical[index], 4),
                "dense": round(dense.get(index, 0.0), 4) if dense else None,
                "snippet": _snippet(row["text"], query_terms),
                "start_offset": int(row["start_offset"]),
                "end_offset": int(row["end_offset"]),
                "citation": citation,
            }
        )

    return {
        "query": query,
        "results": results,
        "count": len(results),
        "backend": backend,
        "dense_used": bool(dense),
        "notes": (
            []
            if dense
            else [
                "Dense scoring was skipped: the indexed passages were embedded with a "
                "different backend. Run reindex to enable it."
            ]
        ),
    }


def stats() -> dict:
    row = db.fetch_one(
        "SELECT COUNT(*) AS chunks, COUNT(DISTINCT document_id) AS documents FROM document_chunks"
    ) or {"chunks": 0, "documents": 0}
    return {
        "chunks": int(row["chunks"]),
        "documents": int(row["documents"]),
        "backend": embeddings.backend_name(),
        "indexed": bool(row["chunks"]),
    }
