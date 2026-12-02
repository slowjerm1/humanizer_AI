"""Detection endpoints."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from backend.app.schemas.models import DetectRequest
from backend.app.services import detection_service
from detection_engine.reports import render_html
from document_processing.extractors import extract_document

router = APIRouter(tags=["detection"])


@router.post("/detect")
async def detect(request: DetectRequest) -> dict:
    return detection_service.analyse(request)


@router.post("/detect/document")
async def detect_document(
    file: UploadFile = File(...),
    include_sentences: bool = True,
    include_paragraphs: bool = True,
) -> dict:
    data = await file.read()
    try:
        extracted = extract_document(data, file.filename or "document.txt")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not extracted.text.strip():
        raise HTTPException(status_code=400, detail="No text could be extracted from the document")
    request = DetectRequest(
        text=extracted.text,
        include_sentences=include_sentences,
        include_paragraphs=include_paragraphs,
    )
    report = detection_service.analyse(request)
    report["document"] = {"filename": extracted.filename, "format": extracted.format}
    return report


@router.get("/detect/report/{report_id}")
async def get_report(report_id: str) -> dict:
    report = detection_service.get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    return report


@router.get("/detect/report/{report_id}/html", response_class=HTMLResponse)
async def get_report_html(report_id: str) -> HTMLResponse:
    report = detection_service.get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    return HTMLResponse(render_html(report))