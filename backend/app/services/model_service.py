"""Local model and engine registry.

The default writing "model" is the deterministic HumaniseAI engine. The
registry records versions and metrics so that an optional locally trained
adapter or detector can be managed without changing the API.
"""

from __future__ import annotations

from pathlib import Path

from ai_engine.engine import WritingEngine, build_engine
from ai_engine.lexicon import data_dir, lexicon_path, load_lexicon
from backend.app.core.config import settings
from backend.app.database import db
from backend.app.services import cache_service
from detection_engine.classifier import load_trained_detector
from detection_engine.service import DetectionService
from document_processing.ocr import ocr_status

_engine: WritingEngine | None = None
_detector: DetectionService | None = None


def get_engine() -> WritingEngine:
    global _engine
    if _engine is None:
        _engine = build_engine(load_lexicon())
    return _engine


def get_detector() -> DetectionService:
    global _detector
    if _detector is None:
        _detector = DetectionService(load_trained_detector(settings.model_dir / "detection_models"))
    return _detector


def reload_models() -> None:
    global _engine, _detector
    _engine = None
    _detector = None


def engine_fingerprint() -> str:
    """Identify the writing configuration for safe cache invalidation."""
    engine = get_engine()
    path = lexicon_path()
    try:
        stat = path.stat()
        lexicon_stamp = f"{stat.st_mtime_ns}:{stat.st_size}"
    except OSError:
        lexicon_stamp = "bundled"
    # The fingerprint includes the resources' mtimes: editing a phrase bank
    # must invalidate cached rewrites, or the API serves output from the old
    # maps while the files on disk say otherwise.
    resources = Path(__file__).resolve().parents[3] / "ai_engine" / "resources"
    stamps = []
    for name in ("phrase_bank.json", "ai_isms.json", "ai_isms_formal.json",
                 "ai_isms_casual.json", "ai_isms_simple.json"):
        path = resources / name
        try:
            stat = path.stat()
            stamps.append(f"{name}:{stat.st_mtime_ns}")
        except OSError:
            stamps.append(f"{name}:missing")
    return (
        f"writer-v2|{engine.lexicon.source}|{engine.lexicon.size}|{lexicon_stamp}|"
        + "|".join(stamps)
    )


def detector_fingerprint() -> str:
    """Identify the active detector and its local model artifacts."""
    detector = get_detector()
    directory = settings.model_dir / "detection_models"
    artifacts = []
    for name in ("model.joblib", "vectorizer.joblib", "metadata.json"):
        path = directory / name
        try:
            stat = path.stat()
            artifacts.append(f"{name}:{stat.st_mtime_ns}:{stat.st_size}")
        except OSError:
            continue
    return f"detector-v1|{detector.model_version}|{','.join(artifacts)}"


def model_status() -> dict:
    engine = get_engine()
    detector = get_detector()
    trained_metadata = detector.trained.metadata if detector.trained else None
    detection_dir = settings.model_dir / "detection_models"
    return {
        "writing_engine": {
            "name": "HumaniseAI Deterministic Writer",
            "version": "0.1.0",
            "type": "rule-based + data-driven lexicon",
            "third_party_llm": False,
            "lexicon_source": engine.lexicon.source,
            "lexicon_entries": engine.lexicon.size,
            "lexicon_license": engine.lexicon.license,
            "asset_lexicon_path": str(lexicon_path()),
            "asset_lexicon_present": lexicon_path().exists(),
        },
        "detection_engine": {
            "name": "HAI-DX",
            "version": detector.model_version,
            "type": "trained classifier" if detector.trained else "interpretable heuristic",
            "third_party_llm": False,
            "trained_metadata": trained_metadata,
            "model_directory": str(detection_dir),
        },
        "paths": {
            "data": str(data_dir()),
            "storage": str(settings.storage_dir),
            "models": str(settings.model_dir),
            "database": str(settings.database_path),
        },
        "ocr": ocr_status(),
        "cache": cache_service.stats(),
        "database": db.database_stats(),
        "optional_local_models": {
            "base_models_directory": str(settings.model_dir / "base_models"),
            "writing_adapters_directory": str(settings.model_dir / "writing_adapters"),
            "note": (
                "An open-weight local model may be added later. The current release "
                "does not require or call one."
            ),
        },
    }