"""Fine-tuned transformer detector: a *measured* AI-likeness signal.

The heuristic scorer measures surface stylometry. A sequence-classification
transformer trained on labelled human/AI corpora (HC3, MAGE, RAID, ...) learns
token-level cues that surface features miss, which is what lifts detection
accuracy on fluent, newest-model text.

The app ships a compact model that needs only NumPy (``compact_transformer.py``).
A larger one replaces it when you train or choose it: training lives in
``training/scripts/train_transformer_detector.py`` and writes to
``models/detection_models/transformer``. When the larger model cannot run, the
compact one is used and the note says why.

Honesty: the returned score is the model's own calibrated probability. It is a
measured signal, not proof, and is always reported with its model id.
"""

from __future__ import annotations

import importlib.util
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from ai_engine.memory import has_free_memory
from detection_engine import compact_transformer
from detection_engine.isolated import call, requirement, shortage_note
from detection_engine.model_store import explain_error, pending_note

# Size assumed for a checkpoint that is not on disk yet (a base-size encoder).
DEFAULT_MODEL_MB = 500

MAX_TOKENS = 512


def default_model_dir() -> Path:
    env = os.environ.get("HUMANISEAI_TRANSFORMER_MODEL_DIR")
    if env:
        return Path(env)
    base = os.environ.get("HUMANISEAI_MODEL_DIR", "models")
    return Path(base) / "detection_models" / "transformer"


def transformer_available() -> bool:
    """True when the optional transformer stack is importable."""
    return all(
        importlib.util.find_spec(name) is not None for name in ("transformers", "torch")
    )


def model_present(directory: Path | None = None) -> bool:
    """True when a fine-tuned checkpoint exists on disk."""
    directory = directory or default_model_dir()
    return (directory / "config.json").exists()


def _resolve_model(directory: Path | None = None) -> str | None:
    """The checkpoint to serve: the local fine-tune, else an explicit override."""
    directory = directory or default_model_dir()
    if (directory / "config.json").exists():
        return str(directory)
    override = os.environ.get("HUMANISEAI_TRANSFORMER_MODEL", "").strip()
    return override or None


@lru_cache(maxsize=2)
def _load(model_ref: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    model = AutoModelForSequenceClassification.from_pretrained(model_ref)
    model.eval()
    return tokenizer, model, torch


def _ai_index(model) -> int:
    """Locate the AI class in an arbitrary label ordering.

    Training writes ``id2label`` so this is deterministic; if a foreign
    checkpoint is used we fall back to common conventions.
    """
    id2label = getattr(model.config, "id2label", {}) or {}
    for index, name in id2label.items():
        lowered = str(name).lower()
        if any(token in lowered for token in ("ai", "fake", "machine", "generated", "chatgpt")):
            return int(index)
    if len(id2label) == 2:
        return 1
    return 1


def _verdict(score: float) -> str:
    if score >= 70:
        return "likely AI-generated"
    if score >= 45:
        return "possibly AI-assisted"
    return "likely human"


def _checkpoint_mb(model_ref: str) -> int:
    weights = list(Path(model_ref).glob("*.safetensors")) or list(Path(model_ref).glob("*.bin"))
    return sum(path.stat().st_size for path in weights) // 1_000_000 or DEFAULT_MODEL_MB


def status(directory: Path | None = None) -> dict[str, Any]:
    """Describe readiness for the model registry / UI, without loading weights."""
    resolved = _resolve_model(directory)
    bundled = compact_transformer.available()
    return {
        "available": bundled or transformer_available(),
        "model": resolved or (compact_transformer.MODEL_ID if bundled else None),
        "bundled": bundled and resolved is None,
        "trained": model_present(directory),
        "model_dir": str(directory or default_model_dir()),
        "note": (
            "The built-in model runs offline. To use a larger one, put a fine-tuned checkpoint in "
            f"{directory or default_model_dir()} (training/scripts/train_transformer_detector.py) or set "
            "HUMANISEAI_TRANSFORMER_MODEL to a Hugging Face model id."
        ),
    }


def score_text(text: str, directory: Path | None = None) -> dict[str, Any]:
    """AI probability (0-100) from the chosen checkpoint, else the built-in model.

    Never raises: anything that prevents scoring comes back as ``score: None``
    with the reason.
    """
    resolved = _resolve_model(directory)
    if resolved is None:
        return compact_transformer.score_text(text)
    result = _score_checkpoint(text.strip(), resolved)
    if result["score"] is not None:
        return result
    fallback = compact_transformer.score_text(text)
    reason = result.get("note") or result.get("error")
    return {**fallback, "note": f"{resolved} was not used: {reason} {fallback['note']}"}


def _score_checkpoint(text: str, resolved: str) -> dict[str, Any]:
    result: dict[str, Any] = {"available": transformer_available(), "model": resolved, "score": None}
    if not result["available"]:
        return {**result, "note": "Install with: pip install -e '.[hf]'."}
    if len(text.split()) < 20:
        return {**result, "note": "Needs at least 20 words for a stable estimate."}
    waiting = pending_note(resolved)
    if waiting:
        return {**result, "note": waiting}
    needed = requirement(_checkpoint_mb(resolved))
    loaded = _load.cache_info().currsize > 0
    if not loaded and not has_free_memory(needed):
        return {**result, "note": shortage_note(needed)}
    try:
        score = round(call(__name__, "classify", {"text": text, "model_ref": resolved}, loaded=loaded) * 100.0, 1)
    except Exception as exc:  # noqa: BLE001 - a signal failure must never break /detect
        return {**result, "error": explain_error(exc, resolved)}
    return {**result, "score": score, "label": _verdict(score),
            "note": "Measured by a locally fine-tuned transformer classifier."}


def classify(text: str, model_ref: str) -> float:
    """P(AI) from the checkpoint. May run in a helper process."""
    tokenizer, model, torch = _load(model_ref)
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    with torch.inference_mode():
        logits = model(**encoded).logits
    return float(torch.softmax(logits, dim=-1)[0][_ai_index(model)])
