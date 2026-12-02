"""Deterministic text transformations.

Two families live here:

* **Writing transforms** improve naturalness, clarity and register. They are
  used by the AI Writing Studio and never intentionally corrupt text.
* **Robustness attacks** reproduce the black-box, query-free attacks from the
  RAID benchmark (Dugan et al., 2024). They exist to evaluate detector
  robustness and are never used by writing modes.

Every transform is seeded, so a configuration always reproduces the same
output. No third-party language model is used anywhere in this module.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from ai_engine.textutils import (
    WORD_RE,
    Span,
    is_probable_proper_noun,
    normalize_spacing,
    preserve_case,
    sentence_spans,
    word_spans,
)


@dataclass
class Change:
    transform: str
    source: str
    target: str
    count: int = 1


@dataclass
class TransformResult:
    text: str
    changes: list[Change] = field(default_factory=list)


class Transform:
    name = "transform"

    def __init__(self, rate: float = 1.0) -> None:
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"rate must be between 0 and 1, got {rate}")
        self.rate = rate

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        raise NotImplementedError


def take(n: int, rate: float, rng: random.Random) -> list[int]:
    """Select exactly ``round(rate * n)`` unique indices, sorted."""
    if n <= 0 or rate <= 0:
        return []
    if rate >= 1:
        return list(range(n))
    k = min(n, int(round(rate * n)))
    return sorted(rng.sample(range(n), k))


def replace_spans(text: str, replacements: list[tuple[int, int, str]]) -> str:
    """Apply non-overlapping replacements from right to left."""
    for start, end, replacement in sorted(replacements, key=lambda item: item[0], reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def _record(changes: list[Change], transform: str, source: str, target: str) -> None:
    for change in changes:
        if change.transform == transform and change.source == source and change.target == target:
            change.count += 1
            return
    changes.append(Change(transform=transform, source=source, target=target))


class PhraseSubstitution(Transform):
    """Replace phrases from a mapping, preserving case and optional removal."""

    def __init__(self, name: str, mapping: dict[str, str], rate: float = 1.0) -> None:
        super().__init__(rate)
        self.name = name
        self.mapping = {key.lower(): value for key, value in mapping.items()}
        alternatives = sorted(self.mapping, key=len, reverse=True)
        pattern = "|".join(re.escape(item) for item in alternatives)
        self.regex = re.compile(rf"(?<![A-Za-z0-9])({pattern})(?![A-Za-z0-9])", re.IGNORECASE)

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        matches = list(self.regex.finditer(text))
        chosen = set(take(len(matches), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index, match in enumerate(matches):
            if index not in chosen:
                continue
            source = match.group(1)
            target = self.mapping.get(source.lower(), source)
            if target:
                target = preserve_case(source, target)
            start, end = match.start(1), match.end(1)
            if not target and end < len(text) and text[end] == " ":
                end += 1
            replacements.append((start, end, target))
            _record(changes, self.name, source, target)
        return TransformResult(normalize_spacing(replace_spans(text, replacements)), changes)


class LexicalSubstitution(Transform):
    """Substitute words using the ASSET-derived human rewrite lexicon."""

    name = "lexical_substitution"

    def __init__(self, rate: float, lexicon) -> None:
        super().__init__(rate)
        self.lexicon = lexicon

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = word_spans(text)
        candidates = [
            (index, span)
            for index, span in enumerate(spans)
            if self.lexicon.candidates(span.text)
            and not is_probable_proper_noun(text, span.start, span.text)
        ]
        chosen = set(take(len(candidates), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index, span in candidates:
            if index not in chosen:
                continue
            target = self.lexicon.choose(span.text, rng)
            if not target:
                continue
            target = preserve_case(span.text, target)
            replacements.append((span.start, span.end, target))
            _record(changes, self.name, span.text, target)
        return TransformResult(replace_spans(text, replacements), changes)


class Contraction(PhraseSubstitution):
    def __init__(self, mapping: dict[str, str], rate: float) -> None:
        super().__init__("contraction", mapping, rate)


class SentenceSplit(Transform):
    """Split overlong sentences at coordinating conjunctions or semicolons."""

    name = "sentence_split"
    DELIMITERS = ("; ", ", and ", ", but ", ", so ", ", yet ")

    def __init__(self, rate: float, min_words: int = 22) -> None:
        super().__init__(rate)
        self.min_words = min_words

    def _split_point(self, sentence: str) -> int | None:
        best: int | None = None
        best_distance = float("inf")
        midpoint = len(sentence) / 2
        for delimiter in self.DELIMITERS:
            start = 0
            while True:
                index = sentence.find(delimiter, start)
                if index == -1:
                    break
                left_words = len(sentence[:index].split())
                right_words = len(sentence[index + len(delimiter):].split())
                if left_words >= 5 and right_words >= 4:
                    distance = abs(index - midpoint)
                    if distance < best_distance:
                        best_distance = distance
                        best = index
                start = index + 1
        return best

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = sentence_spans(text)
        eligible: list[tuple[Span, int]] = []
        for span in spans:
            if len(span.text.split()) < self.min_words:
                continue
            point = self._split_point(span.text)
            if point is not None:
                eligible.append((span, point))
        chosen = set(take(len(eligible), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index, (span, point) in enumerate(eligible):
            if index not in chosen:
                continue
            sentence = span.text
            delimiter = next(
                d for d in self.DELIMITERS if sentence[point:].startswith(d)
            )
            left = sentence[:point].rstrip(" ,;")
            right = sentence[point + len(delimiter):].lstrip()
            if not left or not right:
                continue
            right = right[:1].upper() + right[1:]
            if left[-1] not in ".!?":
                left += "."
            replacement = f"{left} {right}"
            replacements.append((span.start, span.end, replacement))
            _record(changes, self.name, sentence, replacement)
        return TransformResult(replace_spans(text, replacements), changes)


class TransitionInsertion(Transform):
    """Add a restrained discourse marker to a small fraction of sentences."""

    name = "transition"
    MARKERS = ("Also, ", "Still, ", "Even so, ", "That said, ", "At the same time, ")

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = sentence_spans(text)
        eligible = [
            span
            for index, span in enumerate(spans)
            if index > 0
            and not span.text.startswith(("Also,", "Still,", "Even so,", "That said,", "At the same time,", "However,", "Moreover,", "Furthermore,", "In ", "For "))
            and span.text[:1].isupper()
        ]
        chosen = set(take(len(eligible), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index in sorted(chosen):
            span = eligible[index]
            marker = rng.choice(self.MARKERS)
            replacement = marker + span.text[:1].lower() + span.text[1:]
            replacements.append((span.start, span.end, replacement))
            _record(changes, self.name, span.text[:40], marker.strip())
        return TransformResult(replace_spans(text, replacements), changes)


class ContextExpansion(Transform):
    """Add non-factual framing to selected sentences (no invented evidence)."""

    name = "expand"
    FRAMES = (
        "In practical terms, ",
        "To put this another way, ",
        "Seen in context, ",
        "From a practical standpoint, ",
    )

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = sentence_spans(text)
        eligible = [
            span
            for index, span in enumerate(spans)
            if index > 0 and len(span.text.split()) >= 8 and span.text[:1].isupper()
        ]
        chosen = set(take(len(eligible), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index in sorted(chosen):
            span = eligible[index]
            frame = rng.choice(self.FRAMES)
            replacement = frame + span.text[:1].lower() + span.text[1:]
            replacements.append((span.start, span.end, replacement))
            _record(changes, self.name, span.text[:40], frame.strip())
        return TransformResult(replace_spans(text, replacements), changes)


class ParagraphInsertion(Transform):
    """Insert blank-line paragraph breaks between sentences."""

    name = "paragraph"

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = sentence_spans(text)
        gaps = []
        for previous, current in zip(spans, spans[1:], strict=False):
            gap = text[previous.end:current.start]
            if "\n\n" not in gap:
                gaps.append((previous, current))
        chosen = set(take(len(gaps), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index in sorted(chosen):
            previous, current = gaps[index]
            replacements.append((previous.end, current.start, "\n\n"))
            _record(changes, self.name, " ", "\\n\\n")
        return TransformResult(replace_spans(text, replacements), changes)


class SpellingConvention(Transform):
    """Convert between American and British spelling."""

    name = "spelling"

    def __init__(self, mapping: dict[str, str], rate: float, direction: str) -> None:
        super().__init__(rate)
        self.mapping = {key.lower(): value for key, value in mapping.items()}
        self.direction = direction
        self.name = f"spelling:{direction}"

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = [span for span in word_spans(text) if span.text.lower() in self.mapping]
        chosen = set(take(len(spans), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index, span in enumerate(spans):
            if index not in chosen:
                continue
            target = preserve_case(span.text, self.mapping[span.text.lower()])
            replacements.append((span.start, span.end, target))
            _record(changes, self.name, span.text, target)
        return TransformResult(replace_spans(text, replacements), changes)


# ---------------------------------------------------------------------------
# RAID robustness attacks (Dugan et al., 2024). Evaluation use only.
# ---------------------------------------------------------------------------


class ArticleDeletion(Transform):
    """Delete a fraction of the articles a/an/the (RAID theta = 50%)."""

    name = "article_deletion"
    regex = re.compile(r"\b(?:a|an|the)\b", re.IGNORECASE)

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        matches = list(self.regex.finditer(text))
        chosen = set(take(len(matches), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index, match in enumerate(matches):
            if index not in chosen:
                continue
            start, end = match.start(), match.end()
            if end < len(text) and text[end] == " ":
                end += 1
            elif start > 0 and text[start - 1] == " ":
                start -= 1
            replacements.append((start, end, ""))
            _record(changes, self.name, match.group(), "")
        return TransformResult(normalize_spacing(replace_spans(text, replacements)), changes)


class CaseSwap(Transform):
    """Swap the case of a fraction of words (RAID theta = 5%)."""

    name = "upper_lower"

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = word_spans(text)
        chosen = set(take(len(spans), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index in sorted(chosen):
            span = spans[index]
            target = span.text.swapcase()
            replacements.append((span.start, span.end, target))
            _record(changes, self.name, span.text, target)
        return TransformResult(replace_spans(text, replacements), changes)


class WhitespaceAttack(Transform):
    """Insert spaces at a fraction of intra-word character gaps (theta = 20%)."""

    name = "whitespace"

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        gaps = [
            index
            for index in range(len(text) - 1)
            if text[index].isalpha() and text[index + 1].isalpha()
        ]
        chosen = sorted(take(len(gaps), self.rate, rng), reverse=True)
        for index in chosen:
            text = text[: index + 1] + " " + text[index + 1:]
        return TransformResult(text, [Change(self.name, "", " ", len(chosen))] if chosen else [])


class ZeroWidthSpace(Transform):
    """Insert U+200B at every other intra-word gap (RAID theta = 100%)."""

    name = "zero_width_space"

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        gaps: list[int] = []
        for match in WORD_RE.finditer(text):
            start, end = match.span()
            gaps.extend(range(start, end - 1, 2))
        chosen = sorted(take(len(gaps), self.rate, rng), reverse=True)
        for index in chosen:
            text = text[: index + 1] + "​" + text[index + 1:]
        return TransformResult(text, [Change(self.name, "", "U+200B", len(chosen))] if chosen else [])


class HomoglyphAttack(Transform):
    """Replace characters with visually identical Unicode glyphs (theta = 100%)."""

    name = "homoglyph"

    def __init__(self, mapping: dict[str, list[str]], rate: float) -> None:
        super().__init__(rate)
        self.mapping = mapping

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        indices = [index for index, char in enumerate(text) if char in self.mapping]
        chosen = set(take(len(indices), self.rate, rng))
        output = list(text)
        changes: list[Change] = []
        for choice in sorted(chosen):
            index = indices[choice]
            source = text[index]
            target = rng.choice(self.mapping[source])
            output[index] = target
            _record(changes, self.name, source, target)
        return TransformResult("".join(output), changes)


class NumberSwap(Transform):
    """Replace digits inside numeric expressions (RAID theta = 50%)."""

    name = "number_swap"
    regex = re.compile(r"\d+.?\d*")

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        digit_indices = [
            index
            for match in self.regex.finditer(text)
            for index, char in enumerate(text[match.start():match.end()], start=match.start())
            if char.isdigit()
        ]
        chosen = set(take(len(digit_indices), self.rate, rng))
        output = list(text)
        changes: list[Change] = []
        for choice in sorted(chosen):
            index = digit_indices[choice]
            source = text[index]
            alternatives = [digit for digit in "0123456789" if digit != source]
            target = rng.choice(alternatives)
            output[index] = target
            _record(changes, self.name, source, target)
        return TransformResult("".join(output), changes)


class MisspellingAttack(Transform):
    """Apply common misspellings (RAID theta = 20%).

    RAID ranks candidates with GPT-2 log-likelihood. We do not use a language
    model, so candidates are ranked deterministically by in-text frequency
    and first occurrence instead.
    """

    name = "misspelling"

    def __init__(self, mapping: dict[str, str], rate: float) -> None:
        super().__init__(rate)
        self.mapping = {key.lower(): value for key, value in mapping.items()}

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = [span for span in word_spans(text) if span.text.lower() in self.mapping]
        frequency: dict[str, int] = {}
        for span in spans:
            frequency[span.text.lower()] = frequency.get(span.text.lower(), 0) + 1
        ranked = sorted(
            range(len(spans)),
            key=lambda index: (-frequency[spans[index].text.lower()], spans[index].start),
        )
        k = 0 if self.rate <= 0 else len(ranked) if self.rate >= 1 else int(round(self.rate * len(ranked)))
        chosen = set(ranked[:k])
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index, span in enumerate(spans):
            if index not in chosen:
                continue
            target = preserve_case(span.text, self.mapping[span.text.lower()])
            replacements.append((span.start, span.end, target))
            _record(changes, self.name, span.text, target)
        return TransformResult(replace_spans(text, replacements), changes)