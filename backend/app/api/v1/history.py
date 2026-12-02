"""History, dashboard and custom-style endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.app.schemas.models import CustomStyleRequest
from backend.app.services import history_service

router = APIRouter(tags=["history"])


@router.get("/history")
async def history(kind: str = "all", limit: int = 50, offset: int = 0) -> dict:
    result = history_service.list_history(kind, limit, offset)
    # Pagination needs a total to render "page N of M" without guessing.
    result["counts"] = history_service.history_summary()
    result["pagination"] = {"limit": max(1, min(200, limit)), "offset": max(0, offset)}
    return result


@router.get("/history/writing/{session_id}")
async def writing_session(session_id: str) -> dict:
    session = history_service.get_writing_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Writing session not found")
    return session


@router.delete("/history/{kind}/{record_id}")
async def delete_history(kind: str, record_id: str) -> dict:
    if not history_service.delete_history(kind, record_id):
        raise HTTPException(status_code=404, detail="Record not found")
    return {"deleted": True, "id": record_id}


@router.get("/dashboard")
async def dashboard() -> dict:
    return {
        "counts": history_service.dashboard_counts(),
        "recent": history_service.list_history("all", limit=5),
    }


@router.get("/styles")
async def list_styles() -> dict:
    return {"styles": history_service.list_custom_styles()}


@router.post("/styles")
async def save_style(request: CustomStyleRequest) -> dict:
    style_id = history_service.save_custom_style(request.name, request.config)
    return {"id": style_id, "name": request.name, "config": request.config}


@router.delete("/styles/{style_id}")
async def delete_style(style_id: str) -> dict:
    if not history_service.delete_custom_style(style_id):
        raise HTTPException(status_code=404, detail="Style not found")
    return {"deleted": True, "id": style_id}