"""Detection endpoints."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from backend.app.core.config import settings
from backend.app.schemas.models import DetectRequest
from backend.app.services import detection_service
from detection_engine.reports import render_html, render_pdf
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
    ocr: bool = Form(False),
) -> dict:
    data = await file.read()
    try:
        extracted = extract_document(data, file.filename or "document.txt", ocr=ocr)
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


@router.get("/detect/report/{report_id}/pdf")
async def get_report_pdf(report_id: str) -> FileResponse:
    report = detection_service.get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    destination = settings.storage_dir / "reports" / f"{report_id}.pdf"
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            render_pdf(report, destination)
        except RuntimeError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
    return FileResponse(destination, media_type="application/pdf", filename=destination.name)