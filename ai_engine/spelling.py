"""Offline spelling checker.

Uses the word-frequency list bundled with ``pyspellchecker``. No text leaves the
machine. Without that package only the list of common misspellings is checked.
"""

from __future__ import annotations

import math
from functools import lru_cache

from ai_engine import resources
from ai_engine.proofreading_data import EXTRA_WORDS, MISSPELLINGS

LETTERS = "abcdefghijklmnopqrstuvwxyz"
_VOWELS = frozenset("aeiou")
_PREFIXES = (
    "anti", "auto", "bio", "co", "counter", "cyber", "de", "dis", "eco", "geo", "hyper", "in", "inter",
    "intra", "macro", "mega", "meta", "micro", "mid", "mini", "mis", "multi", "neuro", "non", "over", "poly",
    "post", "pre", "pro", "pseudo", "re", "self", "semi", "socio", "sub", "super", "trans", "ultra", "un",
    "under",
)
# suffix -> endings to try on the stem. Verb and plural endings are safe to strip;
# "-ment" or "-ness" are not, because misspellings hide there ("goverment").
_SUFFIXES = (
    ("'s", ("",)), ("s'", ("s", "")), ("ies", ("y",)), ("es", ("", "e")), ("s", ("",)),
    ("ing", ("", "e")), ("ed", ("", "e")), ("er", ("", "e")), ("ers", ("", "e")),
    ("isation", ("ise", "ize")), ("ization", ("ize", "ise")), ("ability", ("able",)),
    ("ally", ("al",)), ("ly", ("",)),
)
# Everyday informal or archaic forms that are not mistakes to correct.
_ACCEPTED = frozenset("ok okay etc vs eg ie et al hmm wow hey hi mr mrs dr prof ltd inc".split())


@lru_cache(maxsize=1)
def _dictionary() -> dict[str, int]:
    try:
        from spellchecker import SpellChecker
    except ImportError:
        return {}
    words = SpellChecker(language="en").word_frequency.dictionary
    # The list is built from real text, so it contains a few common mistakes.
    wrong = set(MISSPELLINGS) | {
        value.lower()
        for value in resources.misspellings().values()
        if value not in {"dependant", "lightening", "wether", "collectable"}
    }
    return {word: count for word, count in words.items() if word not in wrong}


@lru_cache(maxsize=1)
def _spelling_variants() -> dict[str, str]:
    """British spelling -> American, which is what the frequency list knows."""
    return {gb.lower(): us.lower() for us, gb in resources.us_to_gb_spelling().items()}


@lru_cache(maxsize=1)
def _by_shape() -> dict[tuple[str, int], list[str]]:
    index: dict[tuple[str, int], list[str]] = {}
    for word, count in _dictionary().items():
        if count >= 200 and word.isalpha():
            index.setdefault((word[0], len(word)), []).append(word)
    return index


def available() -> bool:
    return bool(_dictionary())


def _listed(word: str) -> bool:
    return (
        word in _dictionary()
        or word in EXTRA_WORDS
        or word in _ACCEPTED
        or word in _spelling_variants()
    )


@lru_cache(maxsize=16_384)
def is_known(word: str) -> bool:
    """True when ``word`` is a word, a regular form of one, or a clear compound."""
    word = word.lower().replace("’", "'")
    if word in MISSPELLINGS:
        return False
    if _listed(word):
        return True
    for suffix, endings in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            stem = word[: -len(suffix)]
            if suffix == "s" and stem.endswith("s"):
                continue  # "acess" is not the plural of "aces"
            for ending in endings:
                # "comming" and "begining" look regular but are not.
                if (_listed(stem + ending) and _dictionary().get(stem + ending, 1000) >= 300
                        and not _bad_doubling(stem, stem + ending, suffix)):
                    return True
            if len(stem) > 4 and stem[-1] == stem[-2] and _listed(stem[:-1]) and _doubles(stem[:-1]):
                return True
    for prefix in _PREFIXES:
        rest = word[len(prefix):]
        if word.startswith(prefix) and len(rest) >= 5 and _dictionary().get(rest, 0) >= 300:
            return True
    return _is_compound(word)


def _doubles(stem: str) -> bool:
    return len(stem) >= 3 and stem[-1] not in _VOWELS and stem[-2] in _VOWELS and stem[-3] not in _VOWELS


def _bad_doubling(stem: str, base: str, suffix: str) -> bool:
    """"stoping" and "planed": one-syllable stems must double their last letter."""
    if suffix not in {"ing", "ed", "er", "ers"} or base != stem:
        return False
    vowels = sum(char in _VOWELS for char in stem)
    return vowels == 1 and _doubles(stem) and stem[-1] not in "wxy"


def _is_compound(word: str) -> bool:
    """New compounds ("smartboard") are not mistakes, but only from common words."""
    dictionary = _dictionary()
    return any(
        dictionary.get(word[:cut], 0) >= 5_000 and dictionary.get(word[cut:], 0) >= 5_000
        for cut in range(4, len(word) - 3)
    )


def _edits(word: str) -> set[str]:
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = {left + right[1:] for left, right in splits if right}
    swaps = {left + right[1] + right[0] + right[2:] for left, right in splits if len(right) > 1}
    replaces = {left + char + right[1:] for left, right in splits if right for char in LETTERS}
    inserts = {left + char + right for left, right in splits for char in LETTERS}
    return deletes | swaps | replaces | inserts


def _cost(source: str, target: str, limit: float = 2.6) -> float:
    """Weighted Damerau distance: slips people really make cost less."""
    rows = [[float(j) for j in range(len(target) + 1)]]
    for i, a in enumerate(source, 1):
        row = [float(i)]
        for j, b in enumerate(target, 1):
            change = 0.0 if a == b else 0.7 if a in _VOWELS and b in _VOWELS else 1.0
            # Doubling a letter, or failing to, is the most common slip of all.
            drop = 0.5 if i > 1 and source[i - 2] == a else 1.0
            add = 0.5 if j > 1 and target[j - 2] == b else 1.0
            best = min(rows[i - 1][j - 1] + change, rows[i - 1][j] + drop, row[j - 1] + add)
            if i > 1 and j > 1 and a == target[j - 2] and source[i - 2] == b:
                best = min(best, rows[i - 2][j - 2] + 0.6)
            row.append(best)
        if min(row) > limit:
            return limit + 1
        rows.append(row)
    return rows[-1][-1]


@lru_cache(maxsize=8_192)
def suggest(word: str, limit: int = 4) -> tuple[tuple[str, float], ...]:
    """Ranked ``(correction, score)`` pairs for a misspelt lower-case word."""
    word = word.lower()
    fixed = MISSPELLINGS.get(word)
    if fixed:
        return ((fixed, 99.0),)
    dictionary = _dictionary()
    if not dictionary:
        return ()
    candidates = {item for item in _edits(word) if dictionary.get(item, 0) >= 100}
    if len(word) >= 5:
        for length in range(len(word) - 2, len(word) + 3):
            candidates.update(_by_shape().get((word[0], length), ()))
    scored = []
    for candidate in candidates:
        if "'" in candidate or len(candidate) < 2:
            continue
        cost = _cost(word, candidate)
        if cost > 2.2:
            continue
        # Changing the first letter is rare, so it needs a strong case.
        penalty = 0.0 if candidate[0] == word[0] else 1.2
        score = math.log10(dictionary[candidate]) - 2.6 * (cost + penalty)
        scored.append((candidate, round(score, 3)))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return tuple(scored[:limit])


def to_dialect(word: str, dialect: str) -> str:
    """Return ``word`` in the wanted spelling ("en-GB", "en-US" or "any")."""
    lower = word.lower()
    if dialect == "en-GB":
        return _american_to_british().get(lower, lower)
    if dialect == "en-US":
        return _spelling_variants().get(lower, lower) if lower != "disc" else lower
    return lower


@lru_cache(maxsize=1)
def _american_to_british() -> dict[str, str]:
    from ai_engine.engine import AMBIGUOUS_US

    return {
        us.lower(): gb.lower()
        for us, gb in resources.us_to_gb_spelling().items()
        if us.lower() not in AMBIGUOUS_US
    }
