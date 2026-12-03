"""Dataset management, detector training and local fine-tuning data export."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.app.services import cache_service
from backend.app.services.model_service import model_status, reload_models
from backend.app.services.training_dataset_service import (
    add_example, detector_csv, export_chat_jsonl, import_csv, list_examples, stats,
)
from detection_engine.classifier import train_from_csv

router = APIRouter(tags=["training"])


class DatasetExample(BaseModel):
    text: str = Field(..., min_length=1, max_length=100_000)
    label: str = Field(..., pattern="^(human|ai|human-written|ai-generated)$")
    input: str = Field(default="", max_length=100_000)
    output: str = Field(default="", max_length=100_000)


@router.get("/training/dataset")
async def dataset_status() -> dict:
    status = stats()
    models = model_status()
    status["ollama"] = models.get("local_llm", {})
    status["detector"] = models.get("detection_engine", {})
    return status


@router.get("/training/dataset/examples")
async def recent_examples(limit: int = Query(20, ge=1, le=100)) -> dict:
    return {"examples": list_examples(limit)}


@router.post("/training/dataset/examples")
async def create_example(payload: DatasetExample) -> dict:
    try:
        record = add_example(payload.text, payload.label, payload.input, payload.output)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"saved": True, "example": record, "dataset": stats()}


@router.post("/training/dataset/import")
async def import_dataset(
    file: UploadFile = File(...),
    text_column: str = Query("text"),
    label_column: str = Query("label"),
    input_column: str = Query("input"),
    output_column: str = Query("output"),
) -> dict:
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file.")
    try:
        content = (await file.read()).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV must be UTF-8 encoded.") from exc
    try:
        result = import_csv(content, text_column, label_column, input_column, output_column)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {**result, "dataset": stats()}


@router.post("/training/dataset/train-detector")
async def train_detector() -> dict:
    current = stats()
    if current["total"] < 20 or current["human"] < 10 or current["ai"] < 10:
        raise HTTPException(
            status_code=400,
            detail="Add at least 20 labelled examples, with at least 10 human and 10 AI examples.",
        )
    try:
        metadata = train_from_csv(detector_csv())
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    reload_models()
    cache_service.clear("detection")
    return {"trained": True, "metadata": metadata, "dataset": stats()}


@router.get("/training/dataset/export/ollama")
async def export_ollama_dataset() -> FileResponse:
    path = export_chat_jsonl()
    if path.stat().st_size == 0:
        raise HTTPException(
            status_code=400,
            detail="No instruction/response pairs yet. Add examples with both input and output fields.",
        )
    return FileResponse(
        path, media_type="application/jsonl", filename="humanizer_ollama_finetune.jsonl"
    )
