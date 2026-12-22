"""Local storage, cache and database maintenance endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException

from backend.app.core.config import settings
from backend.app.database import db
from backend.app.services import cache_service

router = APIRouter(tags=["system"])


def _directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


@router.get("/storage/status")
async def storage_status() -> dict:
    return {
        "database": db.database_stats(),
        "cache": cache_service.stats(),
        "storage": {
            "directory": str(settings.storage_dir),
            "documents_bytes": _directory_size(settings.storage_dir / "documents"),
            "reports_bytes": _directory_size(settings.storage_dir / "reports"),
            "cache_bytes": _directory_size(settings.storage_dir / "cache"),
        },
    }


@router.post("/storage/cache/clear")
async def clear_cache(namespace: str | None = None) -> dict:
    try:
        removed = cache_service.clear(namespace)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"cleared": removed, "cache": cache_service.stats()}


@router.post("/storage/optimize")
async def optimize_storage() -> dict:
    return {
        "database": db.optimize(),
        "cache_entries_pruned": cache_service.prune(),
    }
