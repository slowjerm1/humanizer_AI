"""Model-registry endpoints: versions, metrics, activation, rollback and drift.

The registry tracks every artifact the service serves from disk (the detector,
its calibration, the attribution model, writing lexicons), which version is
currently serving, and how the recent score distribution compares with the
baseline it was accepted on.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.app.schemas.models import (
    ActivateVersionRequest,
    ModelMetricsRequest,
    RegisterModelRequest,
)
from backend.app.services import registry_service

router = APIRouter(tags=["registry"])


@router.get("/registry/models")
def list_models() -> dict:
    return registry_service.summarise()


@router.get("/registry/models/{name}")
def model_versions(name: str) -> dict:
    versions = registry_service.list_versions(name)
    if not versions:
        raise HTTPException(status_code=404, detail=f"No registered model named {name!r}")
    active = next((entry["version"] for entry in versions if entry["is_active"]), None)
    return {"name": name, "active_version": active, "versions": versions}


@router.post("/registry/models")
def register_model(request: RegisterModelRequest) -> dict:
    try:
        return registry_service.register(
            request.name,
            request.version,
            request.kind,
            path=request.path,
            metrics=request.metrics,
            notes=request.notes,
            stage=request.stage,
            artifact_hash=request.artifact_hash,
            activate=request.activate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/registry/models/{name}/activate")
def activate_model(name: str, request: ActivateVersionRequest) -> dict:
    try:
        return registry_service.activate(name, str(request.version))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/registry/models/{name}/rollback")
def rollback_model(name: str) -> dict:
    """Re-activate the most recent version older than the serving one."""
    try:
        return registry_service.rollback(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/registry/models/{name}/versions/{version}/metrics")
def record_metrics(name: str, version: str, request: ModelMetricsRequest) -> dict:
    try:
        return registry_service.record_metrics(name, version, request.metrics)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/registry/drift")
def drift(
    window_days: int = Query(default=1, ge=0, le=30),
    baseline_days: int = Query(default=30, ge=2, le=365),
) -> dict:
    """Compare the recent detection-score distribution with the earlier baseline."""
    return registry_service.detection_drift(window_days=window_days, baseline_days=baseline_days)
