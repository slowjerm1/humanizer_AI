"""POS-filtered synonym candidates from NLTK WordNet (+ spaCy in-context POS).

Controlled lexical substitution: a word is only ever swapped for a WordNet lemma
of the *same part of speech*, so a noun cannot become a verb and a verb cannot
become an adjective. When a spaCy model is available the part of speech is read
from the word's *in-context* usage; otherwise WordNet's dominant sense is used.

Optional: requires the ``nlp`` extra and the WordNet corpus
(``python -m nltk.downloader wordnet omw-1.4``). When either is missing every
function returns an empty result and the writing engine simply skips this step.
"""

from __future__ import annotations

import importlib.util
import os
from functools import lru_cache

# Map Universal POS tags (spaCy) onto WordNet part-of-speech tags.
_UPOS_TO_WORDNET = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}


@lru_cache(maxsize=1)
def _wordnet():
    """Return the WordNet corpus module, or None when unavailable."""
    if importlib.util.find_spec("nltk") is None:
        return None
    try:
        from nltk.corpus import wordnet as wn

        # Forces the corpus to load; raises LookupError when it is not present.
        wn.synsets("test")
        return wn
    except Exception:  # noqa: BLE001 - a missing corpus is not an error
        return None


@lru_cache(maxsize=1)
def _nlp():
    """Return a loaded spaCy pipeline, or None when unavailable."""
    if importlib.util.find_spec("spacy") is None:
        return None
    try:
        import spacy

        return spacy.load(os.environ.get("HUMANISEAI_SPACY_MODEL", "en_core_web_sm"))
    except Exception:  # noqa: BLE001 - a missing model is not an error
        return None


def wordnet_available() -> bool:
    return _wordnet() is not None


def tag_positions(text: str) -> dict[int, str] | None:
    """Map each word's character offset to its WordNet POS tag.

    Returns None when no spaCy model is available, so callers fall back to
    WordNet's dominant sense. Only content words (noun/verb/adjective/adverb)
    are tagged; everything else is intentionally absent.
    """
    nlp = _nlp()
    if nlp is None:
        return None
    positions: dict[int, str] = {}
    try:
        for token in nlp(text):
            tag = _UPOS_TO_WORDNET.get(token.pos_)
            if tag is not None:
                positions[token.idx] = tag
    except Exception:  # noqa: BLE001
        return None
    return positions


def dominant_pos(word: str) -> str | None:
    """WordNet part of speech of a word's dominant sense, or None.

    Lets a caller apply a part-of-speech policy even when no spaCy model is
    installed and in-context tagging is unavailable.
    """
    wn = _wordnet()
    if wn is None:
        return None
    try:
        synsets = wn.synsets(word.lower())
    except Exception:  # noqa: BLE001
        return None
    return synsets[0].pos() if synsets else None


@lru_cache(maxsize=8192)
def synonym_candidates(word: str, pos: str | None = None, limit: int = 8) -> tuple[str, ...]:
    """Single-word synonyms of ``word`` restricted to ``pos`` (or its main sense).

    Only the dominant WordNet sense is used: mixing senses is what produces
    swaps like "a significant result" -> "a pregnant result".
    """
    wn = _wordnet()
    if wn is None or len(word) < 4:
        return ()
    lower = word.lower()
    try:
        synsets = wn.synsets(lower) if pos is None else wn.synsets(lower, pos=pos)
        # The base form is the word itself, not a synonym of it. Comparing the
        # surface form alone missed inflections, so an inflected word could be
        # "swapped" for its own lemma ("nagging" -> "nag", re-inflected into
        # the nonsense "naging").
        base = (wn.morphy(lower, pos) if pos else wn.morphy(lower)) or lower
    except Exception:  # noqa: BLE001
        return ()
    if not synsets:
        return ()
    seen: list[str] = []
    for lemma in synsets[0].lemmas():
        name = lemma.name()
        if "_" in name or not name.isalpha():
            continue
        candidate = name.lower()
        if candidate in {lower, base} or candidate in seen:
            continue
        seen.append(candidate)
        if len(seen) >= limit:
            break
    return tuple(seen)
