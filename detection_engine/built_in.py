"""Combine the two built-in models into one measured probability.

``resources/built_in.json`` is written by
``training/scripts/evaluate_compact_detector.py``. It holds the weights fitted
on texts kept out of training, how far a score moves between excerpts of the
same text, and the accuracy measured on further texts from newer AI models.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

RESOURCE = Path(__file__).parent / "resources" / "built_in.json"
_NOTE = (
    "This is a probability estimate from writing patterns, not proof of authorship. "
    "Short, translated or heavily edited texts are less reliable."
)


def _probability(logit: float) -> float:
    return 100.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))


class BuiltIn:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.version = str(payload["version"])
        self.calibration = payload["calibration"]
        self.benchmark = payload["benchmark"]

    def logit(self, word_logit: float, transformer_logit: float | None) -> float:
        if transformer_logit is None:  # too short for the transformer, or NumPy missing
            fit = self.payload["word_only"]
            return fit["words"] * word_logit + fit["intercept"]
        fit = self.payload["blend"]
        return fit["words"] * word_logit + fit["transformer"] * transformer_logit + fit["intercept"]

    def uncertainty(self, logit: float, words: int) -> dict[str, object]:
        """90% range of the score if another excerpt of this length were checked."""
        move = self.payload["excerpt_spread"] / math.sqrt(max(1, words)) + self.payload["excerpt_floor"]
        low, high, centre = _probability(logit - move), _probability(logit + move), _probability(logit)
        crosses = low < 50 < high
        if crosses or words < 100:
            confidence = "low"
        elif words >= 250:
            confidence = "high"
        else:
            confidence = "medium"
        return {
            "confidence": confidence,
            "margin": round(max(centre - low, high - centre), 1),
            "lower_bound": round(low, 1),
            "upper_bound": round(high, 1),
            "method": "measured",
            "note": _NOTE,
        }

    @staticmethod
    def category(score: float) -> str:
        """The models tell AI from human; they cannot recognise a mixture."""
        if score >= 90:
            return "Very likely AI-generated"
        if score >= 70:
            return "Likely AI-generated"
        if score >= 45:
            return "Unclear: could be either"
        return "Likely human"

    probability = staticmethod(_probability)


@lru_cache(maxsize=1)
def load_built_in() -> BuiltIn | None:
    try:
        return BuiltIn(json.loads(RESOURCE.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError):
        return None
