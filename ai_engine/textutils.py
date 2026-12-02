"""Lightweight, dependency-free text utilities shared across HumaniseAI.

The engine deliberately avoids heavyweight NLP stacks so that the local
writing, detection and quality-assurance services remain fast, auditable
and fully reproducible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

# Hyphens and apostrophes join a word, so "long-term" and "Earth's" stay whole.
# Splitting them produced "long-word" from a "term" -> "word" substitution.
WORD_RE = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")
TOKEN_RE = re.compile(r"\s+|[^\W\d_]+(?:['’][^\W\d_]+)?|\d+(?:[.,]\d+)*|[^\w\s]", re.UNICODE)
SENTENCE_END = {".", "!", "?"}
# A sentence-start test only needs to see the last few characters, so the
# "is this after terminal punctuation" scan is bounded rather than closing over
# the entire document as it is rebuilt character by character in the splitter.
_START_WINDOW = 64
CLOSERS = "\"'”’)]}"
ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
    "fig", "figs", "no", "nos", "approx", "ca", "cf", "al", "ed", "eds", "vol",
    "pp", "p", "inc", "ltd", "co", "corp", "dept", "univ", "assn", "ave", "blvd",
    "gen", "gov", "hon", "rev", "sen", "rep", "supt", "det", "capt", "col", "lt",
    "sgt", "cmdr", "adm", "u.s", "u.k", "e.u", "a.m", "p.m", "ph.d", "m.d", "b.a", "m.a",
}


@dataclass(frozen=True)
class Span:
    """A half-open character span ``[start, end)`` with its surface text."""

    start: int
    end: int
    text: str


def word_spans(text: str) -> list[Span]:
    """Return alphabetic word spans (contractions kept as one word)."""
    return [Span(m.start(), m.end(), m.group()) for m in WORD_RE.finditer(text)]


def words(text: str) -> list[str]:
    return [m.group() for m in WORD_RE.finditer(text)]


def tokenize(text: str) -> list[str]:
    """Tokenise into words, numbers, punctuation and whitespace tokens."""
    return [m.group() for m in TOKEN_RE.finditer(text)]


_COMMA_AND_RE = re.compile(r",\s+(?:and|but|or)\s+", re.IGNORECASE)
CLAUSE_VERBS = (
    "is|are|was|were|has|have|had|can|could|will|would|should|may|might|must|"
    "do|does|did|remains?|continues?|plays?|comes?|makes?|leads?|means?|"
    "requires?|includes?|shows?|provides?|affects?|gives?|takes?|gets?"
)
CLAUSE_VERBS = CLAUSE_VERBS.split("|")
ELLIPSIS_STARTERS = re.compile(
    r"^(?:the|a|an|this|that|these|those|its|their|his|her|our|your|my|some|many|most)\b",
    re.IGNORECASE,
)


def _comma_conjunction_index(sentence: str) -> int | None:
    """Position of the last ", and" whose right side has its own subject+verb."""
    match = None
    for candidate in _COMMA_AND_RE.finditer(sentence):
        right = sentence[candidate.end():].strip()
        tokens = right.split()
        if len(tokens) < 4:
            continue
        # A real clause starts with a subject and contains a verb.
        if not tokens[0][:1].isalpha():
            continue
        clause = re.search(
            r"\b(?:" + "|".join(CLAUSE_VERBS) + r")\b",
            right,
            re.IGNORECASE,
        )
        # Ellipsis is common in list tails ("... and the daily lives of
        # communities across the world."), where the verb is shared with the
        # main clause. Without its own verb, the tail is still a fragment.
        if clause and not ELLIPSIS_STARTERS.match(right):
            match = candidate
    return match.start() if match else None


_SUBJECT_TAIL = {
    "of", "for", "in", "to", "at", "by", "with", "about", "from", "on", "as",
    "into", "over", "under", "between", "among", "through", "during", "the",
    "a", "an", "this", "that", "these", "those", "its", "their", "our", "your",
    "his", "her", "my", "which", "who",
}
_FINITE_VERBS = {
    "is", "are", "was", "were", "has", "have", "had", "can", "could", "will",
    "would", "shall", "should", "may", "might", "must", "does", "do", "did",
}


def _subject_predicate_split(sentence: str, index: int) -> bool:
    """True when splitting here would cut a subject from its verb.

    "The implementation of renewable energy policies can reduce emissions" has
    no finite verb before "can", so a split before "can" strands the subject.
    """
    left_tokens = [token.lower() for token in sentence[:index].replace(",", " ").split()]
    if len(left_tokens) < 3:
        return False
    if any(token in _FINITE_VERBS for token in left_tokens):
        return False
    right_tokens = sentence[index:].lstrip(", ").split()
    if not right_tokens:
        return True
    first = right_tokens[0].lower().strip(",;:")
    # Prepositional continuation or a bare noun: still the same subject.
    if left_tokens[-1] in _SUBJECT_TAIL:
        return True
    return first not in _FINITE_VERBS and first not in {
        "that", "it", "they", "we", "you", "he", "she", "there",
    }


def _has_independent_clause(sentence: str, index: int) -> bool:
    """Decide whether the text after a ", and" split point can stand alone.

    A list tail such as "and the daily lives of communities" shares its verb with
    the main clause and cannot stand alone, while "and the committee reviewed
    every figure" can. The test is a small, documented verb check — not a parser.
    """
    after = sentence[index:]
    match = re.match(r"\s*,\s*(?:and|but|or)\s+", after, re.IGNORECASE)
    if not match:
        return True
    right = after[match.end():].strip()
    if len(right.split()) < 4:
        return False
    return bool(
        re.search(
            r"\b(?:" + "|".join(CLAUSE_VERBS) + r")\b",
            right,
            re.IGNORECASE,
        )
    )


def sentence_spans(text: str) -> list[Span]:
    """Rule-based sentence segmentation with abbreviation handling.

    Returns spans that include terminal punctuation but exclude surrounding
    whitespace. Designed for prose; it intentionally errs on the side of
    keeping abbreviations and decimal numbers intact.
    """
    spans: list[Span] = []
    n = len(text)
    start = 0
    i = 0
    while i < n:
        ch = text[i]
        if ch not in SENTENCE_END:
            i += 1
            continue
        # Consume runs such as "?!" or "...".
        j = i
        while j + 1 < n and text[j + 1] in SENTENCE_END:
            j += 1
        k = j + 1
        while k < n and text[k] in CLOSERS:
            k += 1
        boundary = k >= n or text[k].isspace()
        if boundary and ch == ".":
            prefix = text[max(start, i - _START_WINDOW):i]
            m = re.search(r"([A-Za-z](?:[A-Za-z.]*))[.]$", prefix + ".")
            token = m.group(1).lower().rstrip(".") if m else ""
            if token in ABBREVIATIONS or (len(token) == 1 and token.isalpha()):
                i = j + 1
                continue
            # Decimal numbers: digit on both sides of the dot.
            if i > 0 and i + 1 < n and text[i - 1].isdigit() and text[i + 1].isdigit():
                i += 1
                continue
        if boundary:
            sent_start = start
            while sent_start < i and text[sent_start].isspace():
                sent_start += 1
            if sent_start < k:
                spans.append(Span(sent_start, k, text[sent_start:k]))
            start = k
            i = k
        else:
            i = j + 1
    if start < n:
        sent_start = start
        while sent_start < n and text[sent_start].isspace():
            sent_start += 1
        if sent_start < n:
            spans.append(Span(sent_start, n, text[sent_start:n]))
    return spans


def split_sentences(text: str) -> list[str]:
    return [s.text for s in sentence_spans(text)]


def preserve_case(source: str, target: str) -> str:
    """Apply the capitalisation pattern of ``source`` to ``target``."""
    if not target:
        return target
    if source.isupper():
        return target.upper()
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


def is_probable_proper_noun(text: str, start: int, word: str) -> bool:
    """Heuristic: capitalised words outside sentence starts are likely names."""
    if not word[:1].isupper() or word.isupper():
        return False
    prefix = text[:start].rstrip()
    if not prefix:
        return False
    return prefix[-1] not in ".!?"


def normalize_spacing(text: str) -> str:
    """Collapse accidental double spaces while preserving line breaks."""
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        line = re.sub(r"[ \t]{2,}", " ", line)
        line = re.sub(r"\s+([,.;:!?])", r"\1", line)
        line = re.sub(r"([(\[])\s+", r"\1", line)
        line = re.sub(r"\s+([)\]])", r"\1", line)
        cleaned.append(line.strip())
    return "\n".join(cleaned).strip()


@lru_cache(maxsize=16_384)
def count_syllables(word: str) -> int:
    """Estimate syllables with a vowel-group heuristic (minimum one).

    Pure and repeated heavily by readability and feature extraction, so results
    are memoised by word form. The bounded cache keeps memory flat on large
    documents while removing the regex work for every repeated word.
    """
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    groups = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and groups > 1:
        groups -= 1
    if w.endswith("es") and groups > 1 and not w.endswith(("ses", "xes", "zes", "ches", "shes")):
        groups -= 1
    return max(1, groups)


def content_words(text: str) -> list[str]:
    return [w.lower() for w in words(text) if w.lower() not in FUNCTION_WORDS]


FUNCTION_WORDS = frozenset(
    ["a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "more", "most", "my", "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "out", "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "you", "your"]
)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))