"""HumaniseAI MCP server.

Exposes the local writing, detection, document and quality capabilities over the
Model Context Protocol so an MCP host (an IDE agent, a chat client) can call
them directly:

* Tools are model-controlled actions: rewrite text, detect AI, read or rewrite
  an uploaded document, queue a batch, audit a rewrite, run the eval suite.
* Resources are read-only context the application controls.
* Prompts are user-invoked templates.

Everything runs against the same local services as the HTTP API. No text leaves
the machine unless the caller explicitly enables a configured cloud provider.
"""

from __future__ import annotations

import functools
import json

import anyio
from mcp.server.fastmcp import FastMCP

from ai_engine.config import WritingConfig, WritingMode
from ai_engine.quality import quality_check
from backend.app.core.config import settings
from backend.app.database import db
from backend.app.schemas.models import DetectRequest, WriteRequest
from backend.app.services import (
    detection_service,
    document_service,
    eval_service,
    job_service,
    model_service,
    prompt_service,
    registry_service,
    retrieval_service,
    writing_service,
)

server = FastMCP(
    "HumaniseAI",
    instructions=(
        "Local AI writing and text-intelligence tools. Use `humanize` to rewrite "
        "text as natural human writing, `detect_ai` to estimate AI-likeness, and "
        "the document tools to work with an uploaded library. All processing is "
        "local and deterministic unless a cloud provider is explicitly enabled."
    ),
)


@server.tool()
async def humanize(
    text: str,
    mode: str = "human_written",
    rewrite_level: str = "balanced",
    language: str = "british_english",
    custom_instructions: str = "",
) -> dict:
    """Rewrite a passage so it reads as natural human writing while keeping its meaning.

    ``mode`` is a writing profile (human_written, academic, paraphrase, formal,
    simple, journal, literature_review); ``rewrite_level`` is quality, balanced
    or max; ``language`` is british_english or american_english.
    """
    request = WriteRequest(
        text=text,
        mode=mode,
        rewrite_level=rewrite_level,
        language=language,
        custom_instructions=custom_instructions,
    )
    result = await anyio.to_thread.run_sync(writing_service.write, request)
    return {
        "mode": result["mode"],
        "text": result["text"],
        "changes": len(result["changes"]),
        "warnings": result["warnings"],
        "quality": (result.get("quality") or {}).get("summary"),
        "engine": result["engine"],
        "trace_id": result["trace_id"],
    }


@server.tool()
async def detect_ai(text: str, include_sentences: bool = False) -> dict:
    """Estimate how likely a text is AI-generated, with the signals behind the score."""
    request = DetectRequest(
        text=text,
        include_sentences=include_sentences,
        include_paragraphs=False,
        include_readiness=True,
    )
    report = await anyio.to_thread.run_sync(detection_service.analyse, request)
    return {
        "report_id": report.get("report_id"),
        "score": report.get("score"),
        "category": report.get("category"),
        "probabilities": report.get("probabilities"),
        "attribution": report.get("attribution"),
        "analysis": report.get("analysis"),
        "readiness": report.get("readiness"),
    }


@server.tool()
async def check_quality(original: str, revised: str) -> dict:
    """Audit a rewrite for meaning preservation and quality problems."""
    return await anyio.to_thread.run_sync(quality_check, original, revised)


@server.tool()
async def list_documents(limit: int = 20) -> dict:
    """List documents that have been uploaded to the local library."""
    documents = await anyio.to_thread.run_sync(document_service.list_documents, limit, 0)
    return {"documents": documents, "count": len(documents)}


@server.tool()
async def read_document(document_id: str) -> dict:
    """Return the extracted text and metadata of an uploaded document."""
    document = await anyio.to_thread.run_sync(document_service.get_document, document_id)
    if document is None:
        return {"error": f"No document with id {document_id!r}"}
    return document


@server.tool()
async def rewrite_document(document_id: str, mode: str = "human_written") -> dict:
    """Rewrite a stored document and return the new text plus the change log."""
    try:
        config = WritingConfig(mode=WritingMode(mode))
    except ValueError as exc:
        return {"error": str(exc)}
    try:
        return await anyio.to_thread.run_sync(
            document_service.rewrite_document, document_id, config
        )
    except FileNotFoundError:
        return {"error": f"No document with id {document_id!r}"}


@server.tool()
async def search_library(query: str, limit: int = 8) -> dict:
    """Search the indexed document library and return passages with citations."""
    return await anyio.to_thread.run_sync(retrieval_service.search, query, limit, None)


@server.tool()
async def index_library(document_id: str | None = None) -> dict:
    """Index one document for search, or rebuild the whole library when unnamed."""
    if not document_id:
        return await anyio.to_thread.run_sync(retrieval_service.reindex_all)
    document = await anyio.to_thread.run_sync(document_service.get_document, document_id)
    if document is None:
        return {"error": f"No document with id {document_id!r}"}
    return await anyio.to_thread.run_sync(
        retrieval_service.index_document,
        document_id,
        document.get("text") or "",
        document["filename"],
    )


@server.tool()
async def submit_batch(items: list[dict]) -> dict:
    """Queue a batch of rewrites; poll the returned job id with ``job_status``.

    Each item is a rewrite request, e.g. ``{"text": "...", "mode": "academic"}``.
    """
    return await anyio.to_thread.run_sync(job_service.submit_batch, items)


@server.tool()
async def job_status(job_id: str) -> dict:
    """Return the current state and result of a background job."""
    job = await anyio.to_thread.run_sync(job_service.get, job_id)
    return job or {"error": f"No job with id {job_id!r}"}


@server.tool()
async def run_eval_suite(modes: list[str] | None = None) -> dict:
    """Run the offline quality-eval suite and return the measured metrics."""
    run = functools.partial(eval_service.run_suite, modes, include_detector=True)
    return await anyio.to_thread.run_sync(run)


@server.tool()
async def model_status() -> dict:
    """Report the active writer, detector, served versions and installed extras."""
    status = await anyio.to_thread.run_sync(model_service.model_status)
    return {
        "writing_engine": status["writing_engine"],
        "detection_engine": {
            key: status["detection_engine"][key]
            for key in ("name", "version", "type", "calibration", "attribution")
        },
        "quality_extras": status["quality_extras"],
        "served_versions": await anyio.to_thread.run_sync(registry_service.summarise),
    }


@server.resource(
    "humaniseai://status",
    name="Writing & detection status",
    mime_type="application/json",
)
async def status_resource() -> str:
    """The active writer, detector and installed optional extras."""
    status = await anyio.to_thread.run_sync(model_service.model_status)
    return json.dumps(status, indent=2)


@server.resource(
    "humaniseai://prompts",
    name="Prompt registry",
    mime_type="application/json",
)
async def prompts_resource() -> str:
    """The versioned prompt templates and which version is active."""
    prompts = await anyio.to_thread.run_sync(prompt_service.list_prompts)
    return json.dumps(prompts, indent=2)


@server.resource(
    "humaniseai://registry/models",
    name="Model registry",
    mime_type="application/json",
)
async def registry_resource() -> str:
    """Every registered model version and the version currently serving."""
    return json.dumps(await anyio.to_thread.run_sync(registry_service.summarise), indent=2)


@server.resource(
    "humaniseai://documents",
    name="Document library",
    mime_type="application/json",
)
async def documents_resource() -> str:
    """The documents currently held in the local library."""
    documents = await anyio.to_thread.run_sync(document_service.list_documents, 50, 0)
    return json.dumps(documents, indent=2)


@server.resource(
    "humaniseai://retrieval",
    name="Retrieval index",
    mime_type="application/json",
)
async def retrieval_resource() -> str:
    """How many passages are indexed for search and which embedding backend is used."""
    return json.dumps(await anyio.to_thread.run_sync(retrieval_service.stats), indent=2)


@server.prompt()
def humanize_text(text: str, mode: str = "human_written") -> str:
    """An instruction that asks a model to rewrite a passage as natural writing."""
    return (
        "Rewrite the passage below so it reads as natural human writing rather than "
        f"generated text. Target mode: {mode}. Preserve every fact, number, citation "
        "and technical term exactly, and keep the original meaning. Then call the "
        "`detect_ai` tool on your rewrite to confirm the AI-likeness dropped.\n\n"
        f"{text}"
    )


def main() -> None:
    """Entry point: prepare local state and run the MCP server over stdio."""
    settings.ensure_directories()
    db.init_db()
    job_service.recover()
    server.run()


if __name__ == "__main__":  # pragma: no cover
    main()
