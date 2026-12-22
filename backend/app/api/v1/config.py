"""Configuration and mode discovery endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.services import configuration_service

router = APIRouter(tags=["configuration"])


@router.get("/config")
async def config() -> dict:
    return configuration_service.config_schema()


@router.get("/modes")
async def modes() -> dict:
    return {"modes": configuration_service.available_modes()}