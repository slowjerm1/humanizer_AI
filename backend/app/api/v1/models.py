"""Model management and defensive robustness endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException

from ai_engine.robustness import RAID_RATES, apply_attack, robustness_report
from backend.app.schemas.models import (
    AcceptedPairRequest,
    AttributionTrainRequest,
    CalibrationRequest,
    CloudProviderTestRequest,
    DetectionFeedbackRequest,
    DetectorTestRequest,
    RobustnessRequest,
    TrainDetectorRequest,
)
from backend.app.services import cache_service, model_service
from detection_engine.classifier import train_from_csv
from detection_engine.providers import run_external_checks

router = APIRouter(tags=["models"])


@router.get("/models/status")
def status() -> dict:
    return model_service.model_status()


@router.post("/models/feedback")
def feedback(request: DetectionFeedbackRequest) -> dict:
    """Record a user-verified label for later detector retraining."""
    return model_service.record_feedback(request.text, request.label, request.note)


@router.get("/models/accepted-pairs")
def list_accepted_pairs(limit: int = 50, offset: int = 0) -> dict:
    """Accepted (AI draft -> human rewrite) pairs and the lexicon learned from them."""
    return model_service.accepted_pairs_overview(limit=limit, offset=offset)


@router.post("/models/accepted-pairs")
def record_accepted_pair(request: AcceptedPairRequest) -> dict:
    """Record an accepted AI->human pair so the humanizer learns from it."""
    return model_service.record_accepted_pair(
        ai_text=request.ai_text,
        human_text=request.human_text,
        mode=request.mode.value,
        ai_probability_before=request.ai_probability_before,
        ai_probability_after=request.ai_probability_after,
        note=request.note,
    )


@router.post("/models/train-from-feedback")
def train_from_feedback() -> dict:
    try:
        return model_service.train_from_feedback()
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/models/reload")
def reload_models() -> dict:
    model_service.reload_models()
    cache_service.clear("writing")
    cache_service.clear("detection")
    return {"reloaded": True, "status": model_service.model_status()}


@router.post("/models/test-provider")
def test_provider(request: CloudProviderTestRequest) -> dict:
    try:
        return model_service.test_cloud_provider(request.provider, request.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/models/train-detector")
def train_detector(request: TrainDetectorRequest) -> dict:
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


@router.get("/models/detectors")
def detectors() -> dict:
    """Live state of the detection stack: calibration, attribution, externals."""
    return model_service.detector_overview()


@router.post("/models/train-attribution")
def train_attribution(request: AttributionTrainRequest) -> dict:
    if not Path(request.csv_path).exists():
        raise HTTPException(status_code=404, detail=f"CSV not found: {request.csv_path}")
    try:
        return model_service.train_attribution(
            request.csv_path, request.text_column, request.label_column
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/models/calibrate")
def calibrate(request: CalibrationRequest) -> dict:
    if not Path(request.csv_path).exists():
        raise HTTPException(status_code=404, detail=f"CSV not found: {request.csv_path}")
    try:
        return model_service.calibrate_detector(
            request.csv_path, request.text_column, request.label_column
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/models/test-detectors")
def test_detectors(request: DetectorTestRequest) -> dict:
    """Run every configured external detector on a sample of text."""
    return {"results": run_external_checks(request.text, request.providers)}


@router.get("/robustness/attacks")
def attacks() -> dict:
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
def attack(request: RobustnessRequest) -> dict:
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
def evaluate(request: RobustnessRequest) -> dict:
    detector = model_service.get_detector()
    return robustness_report(request.text, detector.score, seed=request.seed)