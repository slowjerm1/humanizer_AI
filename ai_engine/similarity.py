"""Local semantic similarity via sentence-transformers.

Used as a *meaning-preservation guard*: after a rewrite we compare the original
and the result in embedding space so that anyone can see whether the wording
changed while the meaning held. Cosine similarity is a real measurement, but it
is a coarse one - a high score does not certify factual accuracy - so it is
reported as a percentage with a plain-language verdict and a caveat.

Requires the ``semantic`` extra (``sentence-transformers``). Degrades to
``available: False`` when it is missing.
"""

from __future__ import annotations

import importlib.util
import os
from functools import lru_cache
from typing import Any

from ai_engine.memory import available_memory_mb, has_free_memory

DEFAULT_SIMILARITY_MODEL = os.environ.get(
    "HUMANISEAI_SIMILARITY_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# Torch plus a MiniLM encoder plus its tokenizer peaks above the raw weight
# size; below this much free RAM the native allocator can abort the process, so
# the signal is skipped with a note instead.
REQUIRED_MEMORY_MB = 2000


def similarity_available() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


@lru_cache(maxsize=2)
def _load(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _verdict(score: float) -> str:
    if score >= 90:
        return "meaning preserved"
    if score >= 75:
        return "broadly preserved"
    return "possible drift - review"


def semantic_similarity(
    source: str, candidate: str, model_name: str | None = None
) -> dict[str, Any]:
    """Cosine similarity (0-100) between two texts. Never raises."""
    name = model_name or DEFAULT_SIMILARITY_MODEL
    if not similarity_available():
        return {
            "available": False,
            "model": name,
            "score": None,
            "note": "Install with: pip install 'humaniseai[semantic]'.",
        }
    if not source.strip() or not candidate.strip():
        return {"available": True, "model": name, "score": None, "note": "Empty text."}
    # Only guard the first load; once the model is resident the memory is spent.
    if _load.cache_info().currsize == 0 and not has_free_memory(REQUIRED_MEMORY_MB):
        return {
            "available": True,
            "model": name,
            "score": None,
            "note": (
                f"Skipped to protect the server: needs ~{REQUIRED_MEMORY_MB} MB free "
                f"RAM and only {available_memory_mb()} MB is available right now."
            ),
        }
    try:
        model = _load(name)
        embeddings = model.encode([source, candidate], normalize_embeddings=True)
        raw = float(embeddings[0] @ embeddings[1])
        score = round(max(-1.0, min(1.0, raw)) * 100, 1)
        return {
            "available": True,
            "model": name,
            "score": score,
            "verdict": _verdict(score),
            "note": "Embedding similarity measures wording drift, not factual accuracy.",
        }
    except Exception as exc:  # noqa: BLE001 - a signal failure must never break a rewrite
        return {"available": True, "model": name, "score": None, "error": str(exc)}
