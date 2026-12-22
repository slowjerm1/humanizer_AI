"""Fine-tuned transformer detector: a *measured* AI-likeness signal.

The heuristic scorer measures surface stylometry. A sequence-classification
transformer trained on labelled human/AI corpora (HC3, MAGE, RAID, ...) learns
token-level cues that surface features miss, which is what lifts detection
accuracy on fluent, newest-model text.

This module only *serves* such a model. Training lives in
``training/scripts/train_transformer_detector.py`` and writes to
``models/detection_models/transformer``. Everything degrades to
``available: False`` when the optional stack is missing, so callers never need
to guard - the same contract as ``perplexity.py``.

Honesty: the returned score is the model's own calibrated probability. It is a
measured signal, not proof, and is always reported with its model id.
"""

from __future__ import annotations

import importlib.util
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from ai_engine.memory import available_memory_mb, has_free_memory

# A fine-tuned base encoder plus torch peaks well above the checkpoint size once
# the allocator and intermediate tensors are counted. Below this much free RAM
# loading is skipped with a note rather than risking the server.
REQUIRED_MEMORY_MB = 3000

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


def status(directory: Path | None = None) -> dict[str, Any]:
    """Describe readiness for the model registry / UI, without loading weights."""
    resolved = _resolve_model(directory)
    return {
        "available": transformer_available(),
        "model": resolved,
        "trained": model_present(directory),
        "model_dir": str(directory or default_model_dir()),
        "note": (
            "Serve a fine-tuned checkpoint from "
            f"{directory or default_model_dir()} (run "
            "training/scripts/train_transformer_detector.py), or set "
            "HUMANISEAI_TRANSFORMER_MODEL to a Hugging Face model id."
        ),
    }


def score_text(text: str, directory: Path | None = None) -> dict[str, Any]:
    """Return the transformer AI-probability (0-100) with an honest caveat.

    Never raises: a missing stack, absent checkpoint, offline machine, memory
    pressure or a load error all come back as a dict with ``score: None``.
    """
    resolved = _resolve_model(directory)
    if not transformer_available():
        return {
            "available": False,
            "model": resolved,
            "score": None,
            "note": "Install with: pip install 'humaniseai[hf]'.",
        }
    if resolved is None:
        return {
            "available": True,
            "model": None,
            "score": None,
            "note": (
                "No fine-tuned transformer detector on file. Train one with "
                "training/scripts/train_transformer_detector.py to activate this signal."
            ),
        }
    stripped = text.strip()
    if len(stripped.split()) < 20:
        return {
            "available": True,
            "model": resolved,
            "score": None,
            "note": "Needs at least 20 words for a stable estimate.",
        }
    if _load.cache_info().currsize == 0 and not has_free_memory(REQUIRED_MEMORY_MB):
        return {
            "available": True,
            "model": resolved,
            "score": None,
            "note": (
                f"Skipped to protect the server: needs ~{REQUIRED_MEMORY_MB} MB free "
                f"RAM and only {available_memory_mb()} MB is available right now."
            ),
        }
    try:
        tokenizer, model, torch = _load(resolved)
        encoded = tokenizer(
            stripped, return_tensors="pt", truncation=True, max_length=MAX_TOKENS
        )
        with torch.no_grad():
            logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=-1)[0]
        ai_probability = float(probabilities[_ai_index(model)].item())
        score = round(ai_probability * 100.0, 1)
        return {
            "available": True,
            "model": resolved,
            "score": score,
            "label": _verdict(score),
            "note": "Measured by a locally fine-tuned transformer classifier.",
        }
    except Exception as exc:  # noqa: BLE001 - a signal failure must never break /detect
        return {
            "available": True,
            "model": resolved,
            "score": None,
            "error": str(exc),
        }
