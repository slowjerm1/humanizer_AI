"""Linguistic feature extraction for AI-likeness analysis.

The features mirror the signals used in contemporary detector reports:
sentence-length distribution, vocabulary profile, function-word ratio,
repetition, formulaic phrasing, nominalisation and voice.

These are descriptive linguistic measurements. They are not proof of
authorship and must always be reported with uncertainty.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

from ai_engine import resources
from ai_engine.textutils import count_syllables, sentence_spans, words

FUNCTION_WORDS = resources.function_words()
AI_PHRASES = [phrase.lower() for phrase in resources.ai_phrases()]
HEDGES = {
    "may", "might", "could", "possibly", "probably", "perhaps", "suggests",
    "suggest", "appears", "seem", "seems", "likely", "unlikely", "generally",
    "typically", "often", "sometimes", "relatively", "somewhat", "arguably",
    "potentially", "presumably", "apparently", "tend", "tends", "indicate",
    "indicates",
}
BE_VERBS = {"am", "is", "are", "was", "were", "be", "been", "being"}
AI_STARTERS = (
    "this", "these", "it is", "there is", "there are", "moreover", "furthermore",
    "additionally", "in conclusion", "in summary", "overall", "the study",
    "the research", "the results", "the findings", "in this", "for this",
)
NOMINALIZATION_SUFFIXES = ("tion", "sion", "ment", "ness", "ity", "ence", "ance", "ism")


@dataclass
class FeatureSet:
    char_count: int
    word_count: int
    sentence_count: int
    paragraph_count: int
    avg_sentence_length: float
    sentence_length_std: float
    very_long_sentence_ratio: float
    long_sentence_ratio: float
    very_short_sentence_ratio: float
    mean_word_length: float
    long_word_ratio: float
    function_word_ratio: float
    type_token_ratio: float
    hapax_ratio: float
    bigram_repetition: float
    trigram_repetition: float
    fourgram_repetition: float
    ai_phrase_count: int
    ai_phrase_density: float
    hedging_density: float
    ai_starter_ratio: float
    nominalization_ratio: float
    passive_ratio: float
    contraction_ratio: float
    first_person_ratio: float
    second_person_ratio: float
    question_ratio: float
    comma_per_sentence: float
    citation_density: float
    flesch_reading_ease: float

    def to_dict(self) -> dict[str, float]:
        return {key: round(value, 4) if isinstance(value, float) else value for key, value in asdict(self).items()}


def _ngram_repetition(tokens: list[str], n: int) -> float:
    if len(tokens) < n + 1:
        return 0.0
    # A generator avoids materialising every window as its own list first; the
    # resulting counts are identical, so scores do not change.
    window_count = len(tokens) - n + 1
    ngrams = (tuple(tokens[i:i + n]) for i in range(window_count))
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / window_count


def _ratio(part: float, whole: float) -> float:
    return part / whole if whole else 0.0


_PASSIVE_RE = re.compile(r"^[a-z]+(?:ed|en)$")
_AI_PHRASE_RE = None


def _ai_phrase_re():
    """One alternation over all phrases beats a per-phrase document scan."""
    global _AI_PHRASE_RE
    if _AI_PHRASE_RE is None:
        ordered = sorted(AI_PHRASES, key=len, reverse=True)
        _AI_PHRASE_RE = re.compile("|".join(re.escape(phrase) for phrase in ordered))
    return _AI_PHRASE_RE


def ai_phrase_hits(text: str) -> int:
    """Count formulaic AI phrases in ``text`` with a single regex pass."""
    return len(_ai_phrase_re().findall(text.lower()))


def extract_features(text: str) -> FeatureSet:
    spans = sentence_spans(text)
    sentences = [span.text for span in spans] or ([text.strip()] if text.strip() else [])
    tokens = words(text)
    lower_tokens = [token.lower() for token in tokens]
    word_count = len(tokens)
    sentence_lengths = [len(words(sentence)) for sentence in sentences]
    sentence_count = len(sentences)
    avg_length = _ratio(sum(sentence_lengths), sentence_count)
    variance = _ratio(
        sum((length - avg_length) ** 2 for length in sentence_lengths), sentence_count
    )
    paragraphs = [block for block in re.split(r"\n\s*\n", text) if block.strip()]
    long_words = [token for token in tokens if len(token) >= 7]
    function_count = sum(1 for token in lower_tokens if token in FUNCTION_WORDS)
    counts = Counter(lower_tokens)
    hapax = sum(1 for count in counts.values() if count == 1)
    syllables = sum(count_syllables(token) for token in tokens)
    flesch = 0.0
    if word_count and sentence_count:
        flesch = 206.835 - 1.015 * (word_count / sentence_count) - 84.6 * (syllables / word_count)
    ai_phrase_count = ai_phrase_hits(text)
    hedge_count = sum(1 for token in lower_tokens if token in HEDGES)
    nominalizations = sum(
        1 for token in lower_tokens if token.endswith(NOMINALIZATION_SUFFIXES) and len(token) > 6
    )
    passive = 0
    for index in range(len(lower_tokens) - 1):
        if lower_tokens[index] in BE_VERBS and _PASSIVE_RE.match(lower_tokens[index + 1]):
            passive += 1
    starters = 0
    for sentence in sentences:
        lowered = sentence.lower().lstrip()
        if lowered.startswith(AI_STARTERS):
            starters += 1
    contractions = sum(1 for token in tokens if "'" in token or "’" in token)
    first_person = sum(1 for token in lower_tokens if token in {"i", "me", "my", "we", "our", "us"})
    second_person = sum(1 for token in lower_tokens if token in {"you", "your", "yours"})
    citations = len(re.findall(r"\([A-Z][^()]*\d{4}[a-z]?\)|\[(?:\d+[,\-\s]*)+\]", text))
    return FeatureSet(
        char_count=len(text),
        word_count=word_count,
        sentence_count=sentence_count,
        paragraph_count=len(paragraphs),
        avg_sentence_length=avg_length,
        sentence_length_std=math.sqrt(variance),
        very_long_sentence_ratio=_ratio(
            sum(1 for length in sentence_lengths if length >= 41), sentence_count
        ),
        long_sentence_ratio=_ratio(
            sum(1 for length in sentence_lengths if length >= 25), sentence_count
        ),
        very_short_sentence_ratio=_ratio(
            sum(1 for length in sentence_lengths if 3 <= length <= 8), sentence_count
        ),
        mean_word_length=_ratio(sum(len(token) for token in tokens), word_count),
        long_word_ratio=_ratio(len(long_words), word_count),
        function_word_ratio=_ratio(function_count, word_count),
        type_token_ratio=_ratio(len(counts), word_count),
        hapax_ratio=_ratio(hapax, word_count),
        bigram_repetition=_ngram_repetition(lower_tokens, 2),
        trigram_repetition=_ngram_repetition(lower_tokens, 3),
        fourgram_repetition=_ngram_repetition(lower_tokens, 4),
        ai_phrase_count=ai_phrase_count,
        ai_phrase_density=_ratio(ai_phrase_count * 100, word_count),
        hedging_density=_ratio(hedge_count * 100, word_count),
        ai_starter_ratio=_ratio(starters, sentence_count),
        nominalization_ratio=_ratio(nominalizations, word_count),
        passive_ratio=_ratio(passive, max(1, sentence_count)),
        contraction_ratio=_ratio(contractions, word_count),
        first_person_ratio=_ratio(first_person, word_count),
        second_person_ratio=_ratio(second_person, word_count),
        question_ratio=_ratio(
            sum(1 for sentence in sentences if sentence.rstrip().endswith("?")), sentence_count
        ),
        comma_per_sentence=_ratio(text.count(","), sentence_count),
        citation_density=_ratio(citations * 100, word_count),
        flesch_reading_ease=flesch,
    )


def sentence_feature_dict(sentence: str) -> dict[str, float]:
    """Compact feature set used for sentence-level highlighting.

    Memoised because identical sentences (boilerplate, repeated headings, or a
    re-run over a large document) would otherwise repeat the same tokenisation
    and phrase scans. Results are returned as a fresh dict so callers can never
    mutate the cached value.
    """
    return dict(_sentence_features(sentence))


@lru_cache(maxsize=8_192)
def _sentence_features(sentence: str) -> dict[str, float]:
    tokens = words(sentence)
    lower = [token.lower() for token in tokens]
    count = len(tokens)
    ai_hits = len(_ai_phrase_re().findall(sentence.lower()))
    hedges = sum(1 for token in lower if token in HEDGES)
    nominalizations = sum(
        1 for token in lower if token.endswith(NOMINALIZATION_SUFFIXES) and len(token) > 6
    )
    return {
        "word_count": float(count),
        "mean_word_length": _ratio(sum(len(token) for token in tokens), count),
        "long_word_ratio": _ratio(sum(1 for token in tokens if len(token) >= 7), count),
        "function_word_ratio": _ratio(sum(1 for token in lower if token in FUNCTION_WORDS), count),
        "ai_phrase_hits": float(ai_hits),
        "hedging_density": _ratio(hedges * 100, count),
        "nominalization_ratio": _ratio(nominalizations, count),
        "starts_with_ai": float(sentence.lower().lstrip().startswith(AI_STARTERS)),
        "has_citation": float(bool(re.search(r"\([A-Z][^()]*\d{4}|\[\d+", sentence))),
        "is_question": float(sentence.rstrip().endswith("?")),
    }