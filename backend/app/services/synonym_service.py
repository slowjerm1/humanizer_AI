"""In-place synonym alternatives, the QuillBot click-a-word affordance.

For any word the editor can propose:

* the rewrite engine's own same-class candidates (learned + curated), and
* a curated set of same-class alternatives for the most common editing targets.

Every alternative is filtered through the same word-class rule the rewriter
uses, so a verb never offers an adjective. Nothing is applied automatically:
the caller picks one, which is what keeps the writer in control of the meaning.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ai_engine.textutils import word_spans
from ai_engine.wordclass import class_of, compatible
from ai_engine.words import MEANING_CRITICAL

CURATED_PATH = Path(__file__).resolve().parents[3] / "ai_engine" / "resources" / "synonym_bank.json"


@lru_cache(maxsize=1)
def _curated() -> dict[str, list[str]]:
    if not CURATED_PATH.exists():
        return {}
    return json.loads(CURATED_PATH.read_text())


def _normalise(word: str) -> str:
    return word.strip(".,;:!?()[]{}\"'“”‘’—-").lower()


def alternatives(word: str, context: str = "", limit: int = 6) -> dict:
    """Alternatives for one word, plus the reason a word is left alone."""
    cleaned = _normalise(word)
    if not cleaned:
        return {"word": word, "alternatives": [], "reason": "No word supplied."}
    if class_of(cleaned) == "function":
        return {
            "word": word,
            "class": class_of(cleaned),
            "alternatives": [],
            "reason": (
                "Function words are never replaced: swapping a preposition or a "
                "determiner changes the grammar, not the style."
            ),
        }
    if cleaned in MEANING_CRITICAL:
        return {
            "word": word,
            "class": class_of(cleaned),
            "alternatives": [],
            "reason": (
                f"'{cleaned}' carries the strength of the claim (statistical or "
                "logical force). It is left alone so the meaning cannot drift."
            ),
        }

    found: list[str] = []
    for candidate in _curated().get(cleaned, []):
        if candidate.lower() != cleaned and compatible(cleaned, candidate):
            found.append(candidate)

    try:
        from backend.app.services.model_service import get_engine

        lexicon = get_engine().lexicon
        for target in sorted(lexicon.candidates(cleaned), key=lambda item: -lexicon.candidates(cleaned)[item]):
            if compatible(cleaned, target):
                found.append(target)
    except Exception:  # pragma: no cover - engine optional in unit tests
        pass

    seen: set[str] = set()
    unique: list[str] = []
    for item in found:
        lowered = item.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        unique.append(item)
    unique = unique[:limit]

    in_text = bool(context) and cleaned in context.lower()
    result: dict = {
        "word": word_original(word),
        "class": class_of(cleaned),
        "alternatives": unique,
        "in_context": in_text,
    }
    if not unique:
        result["reason"] = (
            "No same-class alternative in the local vocabulary. The engine will "
            "not offer a wrong-class synonym just to have something to show."
        )
    return result


def word_original(word: str) -> str:
    return word.strip(".,;:!?()[]{}\"'“”‘’—-")


def annotate(text: str, limit: int = 4) -> dict:
    """Words that have alternatives, with offsets for editor highlighting."""
    items = []
    for span in word_spans(text):
        result = alternatives(span.text, text, limit=limit)
        if result["alternatives"]:
            items.append(
                {
                    "word": result["word"],
                    "start": span.start,
                    "end": span.end,
                    "class": result["class"],
                    "alternatives": result["alternatives"],
                }
            )
    return {"word_count": len(word_spans(text)), "replaceable": len(items), "words": items[:200]}
