"""Access to bundled linguistic resources.

All resources are local JSON files. Nothing in this module performs network
access, which keeps the engine deterministic and privacy-preserving.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

_DATA_DIR = Path(__file__).resolve().parent / "resources"


@cache
def _load(name: str) -> Any:
    with (_DATA_DIR / name).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ai_isms() -> dict[str, str]:
    return dict(_load("ai_isms.json"))


def ai_isms_formal() -> dict[str, str]:
    return dict(_load("ai_isms_formal.json"))


def ai_isms_simple() -> dict[str, str]:
    return dict(_load("ai_isms_simple.json"))


def ai_isms_casual() -> dict[str, str]:
    return dict(_load("ai_isms_casual.json"))


def phrase_bank(register: str) -> dict[str, str]:
    """Curated same-word-class replacements per register.

    The bank is applied with ``replace_all`` so that two occurrences of the same
    phrase are both rewritten. Leaving the second copy produced pages where the
    first "utilize" became "use" and the next one stayed, which reads worse than
    doing nothing.
    """
    data = _load("phrase_bank.json")
    return dict(data.get(register, {}))


def lexicon_blocklist() -> dict[str, list[str]]:
    """Substitutions that are never applied, even if a dataset contains them."""
    data = _load("lexicon_blocklist.json")
    return {
        "sources": {item.lower() for item in data.get("sources", [])},
        "targets": {item.lower() for item in data.get("targets", [])},
    }


def lexicon_formal() -> dict[str, str]:
    return dict(_load("lexicon_formal.json"))


def lexicon_casual() -> dict[str, str]:
    return dict(_load("lexicon_casual.json"))


def lexicon_simple() -> dict[str, str]:
    return dict(_load("lexicon_simple.json"))


def condensations() -> dict[str, str]:
    return dict(_load("condensations.json"))


def contractions() -> dict[str, str]:
    return dict(_load("contractions.json"))


def misspellings() -> dict[str, str]:
    return dict(_load("misspellings.json"))


def homoglyphs() -> dict[str, list[str]]:
    return {k: list(v) for k, v in _load("homoglyphs.json").items()}


def us_to_gb_spelling() -> dict[str, str]:
    return dict(_load("spelling_en_us_to_gb.json"))


def function_words() -> frozenset[str]:
    return frozenset(_load("function_words.json"))


def stopwords() -> frozenset[str]:
    return frozenset(_load("stopwords.json"))


def builtin_lexicon() -> dict[str, dict[str, int]]:
    return {k: dict(v) for k, v in _load("builtin_lexicon.json").items()}


def ai_phrases() -> list[str]:
    return list(_load("ai_phrases.json"))