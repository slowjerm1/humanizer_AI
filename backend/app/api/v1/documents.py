"""Document endpoints."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from ai_engine.config import WritingConfig, WritingMode
from backend.app.services import document_service

router = APIRouter(tags=["documents"])


@router.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...), ocr: bool = Form(False)
) -> dict:
    data = await file.read()
    try:
        return await run_in_threadpool(
            document_service.upload,
            data,
            file.filename or "document.txt",
            file.content_type,
            ocr=ocr,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/documents/extract")
async def extract_document_text(
    file: UploadFile = File(...), ocr: bool = Form(False)
) -> dict:
    """Return the text of an uploaded file without storing it."""
    data = await file.read()
    try:
        return await run_in_threadpool(
            document_service.extract_only, data, file.filename or "document.txt", ocr=ocr
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/documents/batch")
async def batch_documents(
    files: list[UploadFile] = File(...),
    operation: str = Form("extract"),
    mode: str = Form("human_written"),
    ocr: bool = Form(False),
) -> dict:
    if operation not in {"extract", "rewrite"}:
        raise HTTPException(status_code=400, detail="operation must be extract or rewrite")
    try:
        config = WritingConfig(mode=WritingMode(mode))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = [
        (await file.read(), file.filename or "document.txt", file.content_type)
        for file in files
    ]
    return {
        "operation": operation,
        "results": await run_in_threadpool(
            document_service.batch_upload, payload, operation, config, ocr=ocr
        ),
    }


@router.get("/documents")
async def list_documents(limit: int = 50, offset: int = 0) -> dict:
    return {"documents": document_service.list_documents(limit, offset)}


@router.get("/documents/{document_id}")
async def get_document(document_id: str) -> dict:
    document = document_service.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@router.get("/documents/{document_id}/export")
async def export_document(document_id: str, format: str = Query("txt", pattern="^(txt|docx|pdf)$")):
    try:
        path = document_service.export(document_id, format)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Document not found") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    media = {
        "txt": "text/plain",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "pdf": "application/pdf",
    }[format]
    return FileResponse(path, media_type=media, filename=path.name)


@router.post("/documents/{document_id}/rewrite")
def rewrite_document(document_id: str, config: dict | None = None) -> dict:
    try:
        return document_service.rewrite_document(document_id, WritingConfig.from_dict(config))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Document not found") from exc


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str) -> dict:
    deleted = document_service.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True, "id": document_id}