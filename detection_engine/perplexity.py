"""GPT-2 perplexity as a *measured* AI-likeness signal.

Perplexity is how surprised a causal language model is by a text: lower values
mean the text is more predictable under that model. Machine-generated prose
commonly sits in a lower-perplexity band than human writing, so this is a real
measurement rather than a hand-asserted constant - but it is model-relative,
sensitive to length and only weakly separating on its own, so it is reported as
one signal with a caveat, never as proof.

Requires the ``perplexity`` extra (``transformers`` + ``torch``). Everything
degrades to ``available: False`` when that stack is missing, so callers never
need to guard.
"""

from __future__ import annotations

import importlib.util
import math
import os
from functools import lru_cache
from typing import Any

from ai_engine.memory import available_memory_mb, has_free_memory

DEFAULT_PERPLEXITY_MODEL = os.environ.get("HUMANISEAI_PERPLEXITY_MODEL", "gpt2")

# Torch plus a small causal LM peaks well above its own weight size once the
# allocator, the tokenizer and the intermediate tensors are counted. Below this
# much free RAM the native allocator can abort the whole process, so the signal
# is skipped with a note instead of risking the server.
REQUIRED_MEMORY_MB = 2500

# Descriptive orientation bands, NOT calibrated thresholds. They help a reader
# place a number; they are replaced by measured cut-offs once a calibration
# exists for the chosen model.
LOW_BAND = 40.0
HIGH_BAND = 90.0

MIN_WORDS = 20


def perplexity_available() -> bool:
    """True when the optional transformer stack is importable."""
    return all(
        importlib.util.find_spec(name) is not None for name in ("transformers", "torch")
    )


@lru_cache(maxsize=2)
def _load(model_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model, torch


def band(perplexity: float | None) -> str | None:
    """Coarse orientation only; see the module docstring."""
    if perplexity is None:
        return None
    if perplexity < LOW_BAND:
        return "low"
    if perplexity > HIGH_BAND:
        return "high"
    return "typical"


def compute_perplexity(
    text: str, model_name: str | None = None, max_tokens: int = 512
) -> dict[str, Any]:
    """Return the GPT-2 perplexity of ``text`` with an honest caveat.

    Never raises: a model download failure, offline machine or too-short input
    all come back as a dict with ``perplexity: None`` and a reason.
    """
    name = model_name or DEFAULT_PERPLEXITY_MODEL
    if not perplexity_available():
        return {
            "available": False,
            "model": name,
            "perplexity": None,
            "note": "Install with: pip install 'humaniseai[perplexity]'.",
        }
    stripped = text.strip()
    if len(stripped.split()) < MIN_WORDS:
        return {
            "available": True,
            "model": name,
            "perplexity": None,
            "note": f"Needs at least {MIN_WORDS} words for a stable estimate.",
        }
    # Only guard the *first* load: once the model is resident, skipping would
    # waste free work, and the memory is already committed.
    if _load.cache_info().currsize == 0 and not has_free_memory(REQUIRED_MEMORY_MB):
        return {
            "available": True,
            "model": name,
            "perplexity": None,
            "note": (
                f"Skipped to protect the server: needs ~{REQUIRED_MEMORY_MB} MB free "
                f"RAM and only {available_memory_mb()} MB is available right now."
            ),
        }
    try:
        tokenizer, model, torch = _load(name)
        encoded = tokenizer(stripped, return_tensors="pt", truncation=True, max_length=max_tokens)
        input_ids = encoded["input_ids"]
        if input_ids.shape[1] < 2:
            return {
                "available": True,
                "model": name,
                "perplexity": None,
                "note": "Tokenised input was too short.",
            }
        with torch.no_grad():
            loss = float(model(input_ids, labels=input_ids).loss)
        # exp(loss) overflows for very implausible text; cap defensively.
        perplexity = math.exp(loss) if loss < 20 else float("inf")
        return {
            "available": True,
            "model": name,
            "perplexity": None if math.isinf(perplexity) else round(perplexity, 2),
            "tokens": int(input_ids.shape[1]),
            "band": band(perplexity),
            "note": "Model-relative and length-sensitive; one weak signal, not proof.",
        }
    except Exception as exc:  # noqa: BLE001 - a signal failure must never break /detect
        return {
            "available": True,
            "model": name,
            "perplexity": None,
            "error": str(exc),
        }
