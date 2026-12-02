"""Model management and defensive robustness endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException

from ai_engine.robustness import RAID_RATES, apply_attack, robustness_report
from backend.app.schemas.models import RobustnessRequest, TrainDetectorRequest
from backend.app.services import cache_service, model_service
from detection_engine.classifier import train_from_csv

router = APIRouter(tags=["models"])


@router.get("/models/status")
async def status() -> dict:
    return model_service.model_status()


@router.post("/models/reload")
async def reload_models() -> dict:
    model_service.reload_models()
    cache_service.clear("writing")
    cache_service.clear("detection")
    return {"reloaded": True, "status": model_service.model_status()}


@router.post("/models/train-detector")
async def train_detector(request: TrainDetectorRequest) -> dict:
    if not Path(request.csv_path).exists():
        raise HTTPException(status_code=404, detail=f"CSV not found: {request.csv_path}")
    try:
        metadata = train_from_csv(
            request.csv_path,
            text_column=request.text_column,
            label_column=request.label_column,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    model_service.reload_models()
    cache_service.clear("detection")
    return {"trained": True, "metadata": metadata}


@router.get("/robustness/attacks")
async def attacks() -> dict:
    return {
        "attacks": [
            {"name": name, "default_rate": rate}
            for name, rate in RAID_RATES.items()
        ],
        "note": (
            "RAID attacks are for defensive detector evaluation only. The synonym "
            "attack uses ASSET-derived substitutions; no third-party LLM is used."
        ),
    }


@router.post("/robustness/attack")
async def attack(request: RobustnessRequest) -> dict:
    if not request.attack:
        raise HTTPException(status_code=400, detail="Specify an attack name")
    try:
        result = apply_attack(request.text, request.attack, seed=request.seed)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "attack": request.attack,
        "text": result.text,
        "changes": [
            {
                "transform": change.transform,
                "source": change.source,
                "target": change.target,
                "count": change.count,
            }
            for change in result.changes
        ],
    }


@router.post("/robustness/evaluate")
async def evaluate(request: RobustnessRequest) -> dict:
    detector = model_service.get_detector()
    return robustness_report(request.text, detector.score, seed=request.seed)