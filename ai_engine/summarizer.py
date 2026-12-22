"""Offline extractive summariser.

Picks the sentences that carry a text's main points and leaves them word for
word, so a summary can never contain a claim the source does not make. Sentences
are ranked by how much of the rest of the text they share vocabulary with
(TextRank over TF-IDF vectors), then chosen so that they do not repeat each other.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from ai_engine.textutils import FUNCTION_WORDS, sentence_spans, word_spans

# length -> (share of the words to keep, fewest sentences, most words)
LENGTHS = {"short": (0.15, 1, 120), "medium": (0.3, 2, 300), "detailed": (0.5, 3, 800)}
MAX_PAIRWISE = 400

_IGNORED = FUNCTION_WORDS | frozenset(
    "also many much one two three may however therefore moreover furthermore thus often well even using used use "
    "new like get make made way ways able across within among various several still yet upon us".split()
)
_CUES = re.compile(
    r"\b(in conclusion|to conclude|in summary|overall|this (?:paper|study|essay|article|report)|we (?:find|found|show|"
    r"argue|propose|conclude)|results? (?:show|suggest|indicate)|findings?|the main|the most important|the key|"
    r"as a result|therefore|because of this|significant(?:ly)?|recommend(?:s|ed|ation)?)\b",
    re.IGNORECASE,
)
_OPENER = re.compile(
    r"^(?:however|moreover|furthermore|additionally|in addition|also|nevertheless|therefore|thus|consequently|"
    r"as a result|for example|for instance|in conclusion|in summary|on the other hand|finally|similarly|likewise|"
    r"meanwhile|indeed|besides|to conclude|overall|firstly|secondly|thirdly|lastly),\s+",
    re.IGNORECASE,
)
_DEPENDENT = re.compile(r"^(?:this|these|those|it|they|he|she|such|that|but|and|so|its|their|both|here|there)\b", re.IGNORECASE)
_EXAMPLE = re.compile(r"^(?:for example|for instance|e\.g\.|such as)\b", re.IGNORECASE)
_REFERENCES = re.compile(r"^\s*#*\s*(?:references|bibliography|works cited|reference list)\s*:?\s*$", re.IGNORECASE | re.MULTILINE)


@dataclass
class _Sentence:
    index: int
    offset: int
    text: str
    paragraph: int
    first_in_paragraph: bool
    terms: Counter
    words: int
    score: float = 0.0


def _stem(word: str) -> str:
    """Fold simple plurals and verb endings so "farmers" and "farmer" count together."""
    for suffix in ("ies", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4 and not word.endswith("ss"):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def _terms(text: str) -> Counter:
    return Counter(
        _stem(word) for word in (span.text.lower() for span in word_spans(text))
        if len(word) > 2 and word not in _IGNORED
    )


def _body(text: str) -> str:
    """Drop the reference list: it is dense in rare words but says nothing."""
    matches = list(_REFERENCES.finditer(text))
    if matches and matches[-1].start() > len(text) * 0.4:
        return text[: matches[-1].start()]
    return text


def _collect(text: str) -> tuple[list[_Sentence], Counter]:
    sentences: list[_Sentence] = []
    headings: Counter = Counter()
    paragraph = 0
    # Lines are joined into paragraphs only where a sentence clearly continues, so
    # PDF line breaks do not cut sentences in half.
    for match in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text):
        block, base = match.group(), match.start()
        lines = block.split("\n")
        # Short first lines without a full stop are headings.
        while lines and len(lines[0].split()) <= 12 and lines[0].strip() and lines[0].rstrip()[-1] not in ".!?:;,\"”)":
            if len(lines) > 1 and lines[1].lstrip()[:1].islower():
                break
            headings.update(_terms(lines[0]))
            base += len(lines[0]) + 1
            lines = lines[1:]
        block = "\n".join(lines)
        if not block.strip():
            continue
        for position, span in enumerate(sentence_spans(block)):
            clean = re.sub(r"\s+", " ", re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", span.text)).strip()
            terms = _terms(clean)
            if len(clean.split()) < 4 or not terms:
                continue
            sentences.append(_Sentence(len(sentences), base + span.start, clean, paragraph, position == 0,
                                       terms, len(clean.split())))
        paragraph += 1
    return sentences, headings


def _vectors(sentences: list[_Sentence]) -> list[dict[str, float]]:
    count = len(sentences)
    seen = Counter(term for sentence in sentences for term in sentence.terms)
    vectors = []
    for sentence in sentences:
        vector = {term: (1 + math.log(freq)) * math.log(1 + count / seen[term]) for term, freq in sentence.terms.items()}
        norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
        vectors.append({term: value / norm for term, value in vector.items()})
    return vectors


def _similarity(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(term, 0.0) for term, value in a.items())


def _centrality(vectors: list[dict[str, float]]) -> list[float]:
    count = len(vectors)
    if count == 1:
        return [1.0]
    if count > MAX_PAIRWISE:
        # Comparing every pair grows with the square of the length, so long texts
        # are compared with the average sentence instead.
        centre: dict[str, float] = {}
        for vector in vectors:
            for term, value in vector.items():
                centre[term] = centre.get(term, 0.0) + value / count
        scores = [_similarity(vector, centre) for vector in vectors]
    else:
        links = [[0.0] * count for _ in range(count)]
        for i in range(count):
            for j in range(i + 1, count):
                links[i][j] = links[j][i] = _similarity(vectors[i], vectors[j])
        totals = [sum(row) or 1.0 for row in links]
        scores = [1.0 / count] * count
        for _ in range(30):
            scores = [
                0.15 / count + 0.85 * sum(links[j][i] / totals[j] * scores[j] for j in range(count) if links[j][i])
                for i in range(count)
            ]
    top = max(scores) or 1.0
    return [score / top for score in scores]


def keywords(text: str, limit: int = 8) -> list[dict]:
    """Most repeated content words, shown in the form the writer used most."""
    forms: dict[str, Counter] = {}
    for span in word_spans(text):
        word = span.text.lower()
        if len(word) > 3 and word not in _IGNORED:
            forms.setdefault(_stem(word), Counter())[word] += 1
    ranked = sorted(forms.values(), key=lambda form: (-sum(form.values()), form.most_common(1)[0][0]))
    return [{"word": form.most_common(1)[0][0], "count": sum(form.values())}
            for form in ranked[:limit] if sum(form.values()) > 1]


def summarize(text: str, length: str = "medium", focus: str = "") -> dict:
    if length not in LENGTHS:
        raise ValueError(f"length must be one of {', '.join(LENGTHS)}")
    body = _body(text)
    sentences, headings = _collect(body)
    original_words = len(text.split())
    empty = {"summary": "", "bullets": [], "sources": [], "keywords": [], "original_words": original_words,
             "summary_words": 0, "original_sentences": len(sentences), "summary_sentences": 0, "reduction": 0,
             "note": "There is not enough prose here to summarise."}
    if not sentences:
        return empty

    vectors = _vectors(sentences)
    focus_terms = _terms(focus)
    title = headings + focus_terms
    last_paragraph = sentences[-1].paragraph
    for sentence, central in zip(sentences, _centrality(vectors), strict=True):
        score = central
        if sentence.first_in_paragraph:
            score += 0.12
        if sentence.paragraph == 0 or (sentence.paragraph == last_paragraph and last_paragraph > 1):
            score += 0.08
        if _CUES.search(sentence.text):
            score += 0.12
        if title:
            score += 0.15 * min(1.0, sum(1 for term in sentence.terms if term in title) / 3)
        if focus_terms:
            score += 2.0 * sum(1 for term in focus_terms if term in sentence.terms) / len(focus_terms)
        # Examples, questions and fragments support a point rather than make one.
        if _EXAMPLE.match(sentence.text) or sentence.text.endswith("?"):
            score -= 0.25
        if sentence.words < 8:
            score -= 0.15
        if sentence.words > 45:
            score -= 0.1
        if _DEPENDENT.match(sentence.text):
            score -= 0.12
        sentence.score = score

    share, fewest, most = LENGTHS[length]
    total = sum(sentence.words for sentence in sentences)
    budget = min(most, max(18, total * share))
    chosen: list[_Sentence] = []
    used = 0
    pool = list(sentences)
    while pool:
        def value(sentence: _Sentence) -> float:
            repeat = max((_similarity(vectors[sentence.index], vectors[other.index]) for other in chosen), default=0.0)
            return sentence.score - 0.7 * repeat

        best = max(pool, key=value)
        pool.remove(best)
        if chosen and used + best.words > budget * 1.15 and len(chosen) >= min(fewest, len(sentences)):
            if used >= budget * 0.8 or len(chosen) >= fewest:
                break
            continue
        chosen.append(best)
        used += best.words
        if used >= budget and len(chosen) >= min(fewest, len(sentences)):
            break
    chosen.sort(key=lambda sentence: sentence.index)

    picked = {sentence.index for sentence in chosen}
    bullets = []
    for sentence in chosen:
        line = sentence.text
        # A linking word makes no sense once the sentence it linked to is gone.
        opener = _OPENER.match(line)
        if opener and sentence.index - 1 not in picked:
            line = line[opener.end():]
            line = line[:1].upper() + line[1:]
        bullets.append(line)
    paragraphs: list[str] = []
    previous = None
    for sentence, line in zip(chosen, bullets, strict=True):
        if length == "detailed" and previous is not None and sentence.paragraph != previous:
            paragraphs.append("\n\n" + line)
        else:
            paragraphs.append((" " if paragraphs else "") + line)
        previous = sentence.paragraph
    summary = "".join(paragraphs)
    summary_words = len(summary.split())
    note = "Sentences are taken word for word from your text; nothing is invented."
    if len(chosen) == len(sentences):
        note = "The text is already short, so every sentence was kept."
    return {
        "summary": summary,
        "bullets": bullets,
        "sources": [{"offset": sentence.offset, "sentence": sentence.index + 1} for sentence in chosen],
        "keywords": keywords(body),
        "original_words": original_words,
        "summary_words": summary_words,
        "original_sentences": len(sentences),
        "summary_sentences": len(chosen),
        "reduction": max(0, round(100 * (1 - summary_words / original_words))) if original_words else 0,
        "note": note,
    }
