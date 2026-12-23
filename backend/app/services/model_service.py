"""Local model and engine registry.

The default writing "model" is the deterministic HumaniseAI engine. The
registry records versions and metrics so that an optional locally trained
adapter or detector can be managed without changing the API.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

from ai_engine.adapters.cloud import (
    CLOUD_PROVIDERS,
    CloudAdapter,
    provider_catalogue,
    test_provider,
)
from ai_engine.adapters.crew import CrewAdapter
from ai_engine.adapters.ollama import OllamaAdapter
from ai_engine.adversarial import LearnedLexicon
from ai_engine.engine import WritingEngine, build_engine
from ai_engine.lexicon import data_dir, lexicon_path, load_lexicon
from backend.app.core.config import settings
from backend.app.database import db
from backend.app.services import cache_service, history_service
from detection_engine import built_in, compact_transformer, word_model
from detection_engine.attribution_model import (
    load_attribution_model,
    train_attribution_from_csv,
)
from detection_engine.benchmark import benchmark_summary
from detection_engine.benchmark import load_benchmark as detection_benchmark
from detection_engine.calibration import fit_from_csv as fit_calibration_from_csv
from detection_engine.classifier import load_trained_detector, train_from_csv
from detection_engine.providers import detector_catalogue
from detection_engine.service import DetectionService
from detection_engine.transformer_detector import status as transformer_status
from document_processing.ocr import ocr_status

_engine: WritingEngine | None = None
_detector: DetectionService | None = None
_ollama: OllamaAdapter | None = None
_cloud: CloudAdapter | None = None
_crew: CrewAdapter | None = None

# Map a cloud provider id to the settings attribute holding its API key.
_CLOUD_KEY_ATTRS = {
    "groq": "groq_api_key",
    "openrouter": "openrouter_api_key",
    "gemini": "gemini_api_key",
}


def get_engine() -> WritingEngine:
    global _engine
    if _engine is None:
        _engine = build_engine(load_lexicon())
    return _engine


def get_ollama_adapter() -> OllamaAdapter:
    global _ollama
    if _ollama is None:
        _ollama = OllamaAdapter(
            host=settings.ollama_host,
            model=settings.ollama_model,
        )
    return _ollama


def get_crew_adapter() -> CrewAdapter:
    global _crew
    if _crew is None:
        _crew = CrewAdapter(host=settings.ollama_host, model=settings.ollama_model)
    return _crew


def get_cloud_adapter(provider: str | None = None, model: str | None = None) -> CloudAdapter:
    """Return a cloud LLM adapter.

    The default (provider-less) adapter is cached; an explicit provider always
    returns a fresh instance so the cache is not clobbered.
    """
    global _cloud
    if provider is None and _cloud is not None:
        return _cloud
    resolved = provider or settings.cloud_llm_provider
    api_key = getattr(settings, _CLOUD_KEY_ATTRS.get(resolved, ""), "")
    adapter = CloudAdapter(provider=resolved, model=model, api_key=api_key)
    if provider is None:
        _cloud = adapter
    return adapter


def get_writer_chain(
    use_local_llm: bool = False,
    use_cloud_llm: bool = False,
    provider: str | None = None,
    model: str | None = None,
    use_crew: bool = False,
) -> list:
    """Ordered writers to try, most-preferred first.

    Cloud requests fail over automatically: the requested provider first, then
    every other cloud provider whose API key is configured, then the local
    Ollama model. The caller falls back to the deterministic engine when this
    list is empty or every entry fails.

    A local-only request never escalates to a cloud provider, because that
    would send the text off the machine without the user asking for it.
    """
    chain: list = []
    if use_crew:
        adapter = get_crew_adapter()
        if adapter.available():
            chain.append(adapter)
        return chain
    if use_local_llm:
        adapter = get_ollama_adapter()
        if adapter.available():
            chain.append(adapter)
        return chain
    if use_cloud_llm:
        requested = (provider or "").strip() or settings.cloud_llm_provider
        if requested not in CLOUD_PROVIDERS:
            requested = None
        ordered = ([requested] if requested else []) + [
            pid for pid in CLOUD_PROVIDERS if pid != requested
        ]
        for pid in ordered:
            if not getattr(settings, _CLOUD_KEY_ATTRS.get(pid, ""), ""):
                continue
            chain.append(
                get_cloud_adapter(
                    provider=pid,
                    model=model if pid == requested else None,
                )
            )
        ollama = get_ollama_adapter()
        if ollama.available():
            chain.append(ollama)
    return chain


def test_cloud_provider(provider: str, model: str | None = None) -> dict:
    """Run a minimal live connection check against a cloud provider."""
    api_key = getattr(settings, _CLOUD_KEY_ATTRS.get(provider, ""), "")
    return test_provider(provider=provider, model=model, api_key=api_key)


def feedback_path() -> Path:
    return settings.storage_dir / "detection_feedback.csv"


def feedback_stats() -> dict:
    """Summarise the collected detection-feedback examples."""
    path = feedback_path()
    counts = {"ai": 0, "human": 0, "mixed": 0}
    total = 0
    if path.exists():
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    label = (row.get("label") or "").strip().lower()
                    if label in counts:
                        counts[label] += 1
                        total += 1
        except OSError:
            pass
    return {
        "path": str(path),
        "counts": counts,
        "total": total,
        # The classifier needs a balanced binary split; 'mixed' rows are excluded.
        "trainable": counts["ai"] >= 10 and counts["human"] >= 10,
    }


def record_feedback(text: str, label: str, note: str = "") -> dict:
    """Append a user-verified label so the detector can later be retrained."""
    path = feedback_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(["text", "label", "note", "created_at"])
        writer.writerow([text, label, note, datetime.now(timezone.utc).isoformat()])
    return feedback_stats()


def train_from_feedback() -> dict:
    """Train the detector from accumulated feedback (ai/human rows only)."""
    stats = feedback_stats()
    if not stats["trainable"]:
        raise ValueError(
            "Need at least 10 'ai' and 10 'human' feedback examples before training."
        )
    filtered = settings.storage_dir / "detection_feedback_training.csv"
    rows = 0
    with feedback_path().open("r", encoding="utf-8", newline="") as src, filtered.open(
        "w", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=["text", "label"])
        writer.writeheader()
        for row in reader:
            label = (row.get("label") or "").strip().lower()
            text = (row.get("text") or "").strip()
            if label in {"ai", "human"} and text:
                writer.writerow({"text": text, "label": label})
                rows += 1
    if rows < 20:
        raise ValueError("Not enough usable ai/human rows to train a detector.")
    metadata = train_from_csv(str(filtered), text_column="text", label_column="label")
    reload_models()
    cache_service.clear("detection")
    return {"trained": True, "examples": rows, "metadata": metadata}


def record_accepted_pair(
    *,
    ai_text: str,
    human_text: str,
    mode: str,
    ai_probability_before: float | None = None,
    ai_probability_after: float | None = None,
    note: str = "",
) -> dict:
    """Store an accepted (AI draft -> human rewrite) pair and learn from it.

    The pair is persisted for LoRA fine-tuning and also fed to the learned
    lexicon, so later best-of-N rewrites reuse the consistent substitutions the
    user accepted. All learning is local and offline.
    """
    pair_id = history_service.save_accepted_pair(
        ai_text=ai_text,
        human_text=human_text,
        mode=mode,
        ai_probability_before=ai_probability_before,
        ai_probability_after=ai_probability_after,
        note=note,
    )
    lexicon = LearnedLexicon(settings.storage_dir)
    learned = lexicon.observe([(ai_text, human_text)])
    return {
        "saved": True,
        "id": pair_id,
        "learned_substitutions": len(learned),
        "lexicon": lexicon.summary(),
        "stats": history_service.accepted_pair_stats(),
    }


def accepted_pairs_overview(limit: int = 50, offset: int = 0) -> dict:
    """Stored accepted pairs plus the lexicon learned from them."""
    lexicon = LearnedLexicon(settings.storage_dir)
    return {
        "stats": history_service.accepted_pair_stats(),
        "pairs": history_service.list_accepted_pairs(limit=limit, offset=offset),
        "lexicon": lexicon.summary(),
        "lora": {
            "adapter_dir": str(settings.model_dir / "writing_adapters" / "lora_humanizer"),
            "script": "training/scripts/train_lora_writer.py",
            "min_pairs": 8,
            "note": (
                "Fine-tune a LoRA adapter on the accepted pairs with "
                "python training/scripts/train_lora_writer.py (needs the 'train' extra)."
            ),
        },
    }


def get_detector() -> DetectionService:
    global _detector
    if _detector is None:
        _detector = DetectionService(load_trained_detector(settings.model_dir / "detection_models"))
    return _detector


def train_attribution(csv_path: str, text_column: str = "text", label_column: str = "label") -> dict:
    """Train the multi-class generator-attribution model and reload the detector."""
    metadata = train_attribution_from_csv(
        csv_path,
        text_column=text_column,
        label_column=label_column,
        output_dir=settings.model_dir / "detection_models",
    )
    reload_models()
    cache_service.clear("detection")
    return {"trained": True, "metadata": metadata}


def calibrate_detector(csv_path: str, text_column: str = "text", label_column: str = "label") -> dict:
    """Fit the score->probability calibration from a labelled CSV and reload."""
    detector = get_detector()
    result = fit_calibration_from_csv(
        csv_path,
        text_column=text_column,
        label_column=label_column,
        score_fn=detector.score,
        output_dir=settings.model_dir / "detection_models",
    )
    reload_models()
    cache_service.clear("detection")
    return result


def active_benchmark() -> dict | None:
    """The user's own evaluation when there is one, else the built-in models'."""
    detector = get_detector()
    return load_benchmark() or (detector.built_in.benchmark if detector.built_in else None)


def detector_overview() -> dict:
    """Live state of the detection stack: calibration, attribution, externals."""
    detector = get_detector()
    attribution = load_attribution_model(settings.model_dir / "detection_models")
    return {
        "calibration": detector.calibration_status(),
        "attribution": {
            "active": attribution is not None,
            "classes": attribution.classes if attribution else [],
            "metrics": (attribution.metadata.get("metrics") if attribution else None),
        },
        "benchmark": active_benchmark(),
        "transformer_detector": transformer_status(settings.model_dir / "detection_models" / "transformer"),
        "external_detectors": detector_catalogue(),
        "quality_extras": quality_extras_status(),
    }


def quality_extras_status() -> dict:
    """Report which optional quality/measurement extras are installed.

    Every entry is advisory: the pipeline works without any of them, so the UI
    can show what is active and how to enable the rest instead of silently
    degrading.
    """
    from ai_engine.grammar import grammar_available
    from ai_engine.similarity import similarity_available
    from ai_engine.synonyms import wordnet_available
    from detection_engine.perplexity import perplexity_available

    return {
        "perplexity": {
            "id": "perplexity",
            "label": "Perplexity (GPT-2)",
            "available": perplexity_available(),
            "kind": "measurement",
            "note": "Measured AI-likeness signal on the detection report.",
            "install": "pip install -e '.[hf]'",
        },
        "semantic_similarity": {
            "id": "semantic_similarity",
            "label": "Semantic similarity (sentence-transformers)",
            "available": similarity_available(),
            "kind": "measurement",
            "note": "Meaning-preservation guard across a rewrite.",
            "install": "pip install 'humaniseai[semantic]'",
        },
        "grammar": {
            "id": "grammar",
            "label": "Extra grammar rules (LanguageTool)",
            "available": grammar_available(),
            "kind": "quality",
            "note": "Optional. The built-in offline proofreader is used without it.",
            "install": "pip install 'humaniseai[grammar]'",
        },
        "wordnet_synonyms": {
            "id": "wordnet_synonyms",
            "label": "POS-filtered synonyms (NLTK WordNet)",
            "available": wordnet_available(),
            "kind": "quality",
            "note": "Controlled synonym expansion for paraphrasing modes.",
            "install": "pip install 'humaniseai[nlp]' then python -m nltk.downloader wordnet omw-1.4",
        },
    }


def benchmark_path() -> Path:
    return settings.model_dir / "detection_models" / "benchmark.json"


def load_benchmark() -> dict | None:
    """Read the last measured benchmark (written by training/scripts/evaluate_detector)."""
    return benchmark_summary(settings.model_dir)


def load_benchmark_raw() -> dict | None:
    """The stored benchmark without derived rates."""
    return detection_benchmark(settings.model_dir)


def reload_models() -> None:
    global _engine, _detector, _ollama, _cloud, _crew
    _engine = None
    _detector = None
    _ollama = None
    _cloud = None
    _crew = None


def engine_fingerprint() -> str:
    """Identify the writing configuration for safe cache invalidation."""
    from ai_engine.synonyms import wordnet_available

    engine = get_engine()
    path = lexicon_path()
    try:
        stat = path.stat()
        lexicon_stamp = f"{stat.st_mtime_ns}:{stat.st_size}"
    except OSError:
        lexicon_stamp = "bundled"
    # WordNet availability changes paraphrasing output, so it belongs in the key.
    return (
        f"writer-v2|{engine.lexicon.source}|{engine.lexicon.size}|"
        f"{lexicon_stamp}|wordnet={wordnet_available()}"
    )


def detector_fingerprint() -> str:
    """Identify the active detector and its local model artifacts."""
    detector = get_detector()
    directory = settings.model_dir / "detection_models"
    artifacts = []
    for name in (
        "model.joblib",
        "vectorizer.joblib",
        "metadata.json",
        "calibration.json",
        "attribution_model.joblib",
        "attribution_metadata.json",
    ):
        path = directory / name
        try:
            stat = path.stat()
            artifacts.append(f"{name}:{stat.st_mtime_ns}:{stat.st_size}")
        except OSError:
            continue
    if detector.built_in:  # results saved by an older built-in model must not be reused
        for path in (compact_transformer.RESOURCE, word_model.RESOURCE, built_in.RESOURCE):
            stat = path.stat()
            artifacts.append(f"{path.name}:{stat.st_mtime_ns}:{stat.st_size}")
    return f"detector-v1|{detector.model_version}|{','.join(artifacts)}"


def model_status() -> dict:
    engine = get_engine()
    detector = get_detector()
    trained_metadata = detector.trained.metadata if detector.trained else None
    detection_dir = settings.model_dir / "detection_models"
    ollama = get_ollama_adapter()
    providers = provider_catalogue()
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
        "local_llm": ollama.status(),
        "crew_llm": get_crew_adapter().status(),
        "cloud_llm": {
            "name": "Cloud LLM",
            "third_party_llm": True,
            "available": any(entry["configured"] for entry in providers),
            "default_provider": settings.cloud_llm_provider,
            "providers": providers,
        },
        "detection_engine": {
            "name": "HAI-DX",
            "version": detector.model_version,
            "type": (
                "built-in transformer and word-pattern model"
                if detector.built_in
                else "trained classifier"
                if detector.trained
                else "interpretable heuristic"
            ),
            "third_party_llm": False,
            "trained_metadata": trained_metadata,
            "model_directory": str(detection_dir),
            "feedback": feedback_stats(),
            "calibration": detector.calibration_status(),
            "attribution": {
                "active": detector.attribution_model is not None,
                "classes": detector.attribution_model.classes if detector.attribution_model else [],
                "metrics": (
                    detector.attribution_model.metadata.get("metrics")
                    if detector.attribution_model
                    else None
                ),
            },
            "external_detectors": detector_catalogue(),
            "transformer_detector": transformer_status(detection_dir / "transformer"),
            "benchmark": active_benchmark(),
        },
        "quality_extras": quality_extras_status(),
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
                "Optional generative models can be used when use_local_llm=true "
                "(local Ollama) or use_cloud_llm=true (third-party cloud provider). "
                "The deterministic engine remains the default and always works offline."
            ),
        },
    }
