"""Local embedding backend used by the retrieval layer.

Two backends, chosen automatically:

* ``sentence-transformers`` (the ``semantic`` extra) when it is installed and
  there is enough free memory. It is the same MiniLM encoder the similarity
  guard uses, so the two features share one resident model.
* A dependency-free hashed bag-of-words fallback: unigrams and bigrams hashed
  into a fixed number of dimensions with sublinear term weighting. It is
  deterministic and always available, so retrieval keeps working on a machine
  with no optional extras installed.

Both return L2-normalised vectors, so a dot product is the cosine similarity and
a stored vector is comparable to a query vector of the same backend.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from functools import lru_cache

from ai_engine.memory import has_free_memory
from ai_engine.similarity import DEFAULT_SIMILARITY_MODEL, similarity_available
from ai_engine.textutils import FUNCTION_WORDS

FALLBACK_NAME = "hashed-bow"
FALLBACK_DIM = 512

# Torch plus MiniLM needs roughly this much free RAM to load safely; below it the
# native allocator can abort the process, so the fallback is used instead.
REQUIRED_MEMORY_MB = 2000

_FEATURE_RE = re.compile(r"[a-z0-9][a-z0-9']*")


def _load_model(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


_load_model = lru_cache(maxsize=2)(_load_model)


def _forced() -> str:
    """An explicit backend override from the environment ("" when unset)."""
    return os.environ.get("HUMANISEAI_EMBEDDINGS_BACKEND", "").strip().lower()


def backend_name() -> str:
    """The embedding backend that would be used right now.

    ``HUMANISEAI_EMBEDDINGS_BACKEND=hashed`` forces the dependency-free
    fallback (fast, deterministic, no model download); ``sentence`` forces the
    encoder. Anything else auto-selects.
    """
    forced = _forced()
    if forced.startswith("hashed"):
        return FALLBACK_NAME
    if forced.startswith("sentence") or (
        similarity_available()
        # Only defer to the fallback before the encoder has been loaded once;
        # after that the memory is already spent and reusing it costs nothing.
        and not (_load_model.cache_info().currsize == 0 and not has_free_memory(REQUIRED_MEMORY_MB))
    ):
        return f"sentence-transformers:{DEFAULT_SIMILARITY_MODEL}"
    return FALLBACK_NAME


def dimension() -> int:
    """Vector length for the active backend."""
    if backend_name() == FALLBACK_NAME:
        return FALLBACK_DIM
    try:
        return int(_load_model(DEFAULT_SIMILARITY_MODEL).get_sentence_embedding_dimension())
    except Exception:  # noqa: BLE001 - fall back rather than fail an index
        return FALLBACK_DIM


def _features(text: str) -> dict[str, int]:
    tokens = [
        token
        for token in _FEATURE_RE.findall(text.lower())
        if len(token) > 1 and token not in FUNCTION_WORDS
    ]
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    for first, second in zip(tokens, tokens[1:], strict=False):
        bigram = f"{first} {second}"
        counts[bigram] = counts.get(bigram, 0) + 1
    return counts


def _hashed_vector(text: str) -> list[float]:
    vector = [0.0] * FALLBACK_DIM
    for feature, count in _features(text).items():
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        index = value % FALLBACK_DIM
        sign = 1.0 if (value // FALLBACK_DIM) % 2 == 0 else -1.0
        # Sublinear term frequency so a repeated word does not dominate.
        vector[index] += sign * (1.0 + math.log(count))
    norm = math.sqrt(sum(component * component for component in vector))
    if norm == 0.0:
        return vector
    return [round(component / norm, 6) for component in vector]


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts with the active backend. Never raises."""
    if not texts:
        return []
    if backend_name() != FALLBACK_NAME:
        try:
            model = _load_model(DEFAULT_SIMILARITY_MODEL)
            encoded = model.encode(list(texts), normalize_embeddings=True)
            return [[round(float(value), 6) for value in row] for row in encoded]
        except Exception:  # noqa: BLE001 - a backend failure must not lose the index
            pass
    return [_hashed_vector(text) for text in texts]


def cosine(left: list[float], right: list[float]) -> float:
    """Cosine similarity of two vectors (0.0 when either is empty or mismatched)."""
    if not left or not right or len(left) != len(right):
        return 0.0
    return float(sum(a * b for a, b in zip(left, right, strict=True)))
