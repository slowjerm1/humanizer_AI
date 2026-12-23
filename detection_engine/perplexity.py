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

from ai_engine.memory import has_free_memory
from detection_engine.isolated import call, requirement, roomy, shortage_note
from detection_engine.model_store import explain_error, pending_note

DEFAULT_PERPLEXITY_MODEL = os.environ.get("HUMANISEAI_PERPLEXITY_MODEL", "gpt2")

# File sizes in MB. When the default model does not fit in free memory its
# smaller sibling is used instead; when neither fits, the signal is skipped with
# a note.
MODEL_MB = {"gpt2": 500, "distilgpt2": 340}
SMALLER_MODEL = {"gpt2": "distilgpt2"}
UNKNOWN_MODEL_MB = 1000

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


_resident: str | None = None  # name of the model held by ``_load``


@lru_cache(maxsize=1)
def _load(model_name: str):
    global _resident
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    _resident = model_name
    return tokenizer, model, torch


def _choose_model(name: str) -> tuple[str | None, int]:
    """The largest model that fits, or ``None`` and the memory that was missing."""
    candidates = [name] + ([SMALLER_MODEL[name]] if name in SMALLER_MODEL else [])
    if _load.cache_info().currsize and _resident in candidates:
        return _resident, 0
    needed = 0
    for candidate in candidates:
        needed = requirement(MODEL_MB.get(candidate, UNKNOWN_MODEL_MB))
        if has_free_memory(needed):
            return candidate, 0
    return None, needed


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
    text: str, model_name: str | None = None, max_tokens: int = 512, quick: bool = False
) -> dict[str, Any]:
    """Return the GPT-2 perplexity of ``text`` with an honest caveat.

    Never raises: a download in progress, an offline machine or a short input
    all come back as a dict with ``perplexity: None`` and a reason. ``quick``
    skips the measurement when the model would have to be started just for it.
    """
    name = model_name or DEFAULT_PERPLEXITY_MODEL
    result: dict[str, Any] = {"available": perplexity_available(), "model": name, "perplexity": None}
    if not result["available"]:
        return {**result, "note": 'Not installed. Run: pip install -e ".[hf]" and restart the app.'}
    stripped = text.strip()
    if len(stripped.split()) < MIN_WORDS:
        return {**result, "note": f"Needs at least {MIN_WORDS} words for a stable estimate."}
    loaded = _load.cache_info().currsize > 0
    if quick and not loaded and not roomy():
        return {**result, "note": "Not measured here because memory is short. Use the AI Detector to measure it."}
    chosen, missing = _choose_model(name)
    if chosen is None:
        return {**result, "note": shortage_note(missing)}
    result["model"] = chosen
    waiting = pending_note(chosen, MODEL_MB.get(chosen))
    if waiting:
        return {**result, "note": waiting, "pending": True}
    try:
        arguments = {"text": stripped, "model_name": chosen, "max_tokens": max_tokens}
        loss, tokens = call(__name__, "measure_loss", arguments, loaded=loaded)
    except Exception as exc:  # noqa: BLE001 - a signal failure must never break /detect
        return {**result, "error": explain_error(exc, chosen)}
    if tokens < 2:
        return {**result, "note": "Tokenised input was too short."}
    # exp(loss) overflows for very implausible text; cap defensively.
    value = math.exp(loss) if loss < 20 else float("inf")
    note = "Model-relative and length-sensitive; one weak signal, not proof."
    if chosen != name:
        note = f"Used the smaller {chosen} because memory is short. {note}"
    return {
        **result,
        "perplexity": None if math.isinf(value) else round(value, 2),
        "tokens": tokens,
        "band": band(value),
        "note": note,
    }


def measure_loss(text: str, model_name: str, max_tokens: int) -> tuple[float, int]:
    """Average prediction loss per token. May run in a helper process."""
    tokenizer, model, torch = _load(model_name)
    input_ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens)["input_ids"]
    if input_ids.shape[1] < 2:
        return 0.0, int(input_ids.shape[1])
    with torch.inference_mode():
        return float(model(input_ids, labels=input_ids).loss), int(input_ids.shape[1])
