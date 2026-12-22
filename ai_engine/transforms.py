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
    FUNCTION_WORDS,
    WORD_RE,
    Span,
    _comma_conjunction_index,
    _has_independent_clause,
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


_VOWELS = "aeiou"
# WordNet parts of speech treated as modifiers: adjective, satellite adjective
# and adverb. Only these are substituted by PosSynonymSubstitution.
_MODIFIER_POS = frozenset({"a", "s", "r"})


def _vowel_groups(word: str) -> int:
    """Count vowel clusters, a spelling-based syllable estimate."""
    groups = 0
    previous_vowel = False
    for char in word:
        is_vowel = char in _VOWELS
        if is_vowel and not previous_vowel:
            groups += 1
        previous_vowel = is_vowel
    return groups


def _needs_consonant_doubling(stem: str) -> bool:
    """True when a vowel suffix doubles the stem's final consonant.

    Only a one-syllable consonant-vowel-consonant stem doubles ("nag" ->
    "nagging", "stop" -> "stopping"). A longer stem is left alone because the
    doubling then depends on stress, which spelling does not reveal ("offer" ->
    "offering", never "offerring"). The letters w, x and y are never doubled.
    """
    if len(stem) < 3:
        return False
    last, middle, first = stem[-1], stem[-2], stem[-3]
    return (
        last not in _VOWELS
        and last not in "wxy"
        and middle in _VOWELS
        and first not in _VOWELS
        and _vowel_groups(stem) == 1
    )


def preserve_inflection(source: str, target: str, pos: str | None = None) -> str:
    """Match a substitution target's endings to the word it replaces.

    The verb endings ("ing"/"ed") are only carried over when the replaced word
    is a verb or its part of speech is unknown. A gerund or a noun that merely
    ends in "-ing" (e.g. the noun "farming" -> "husbandry") must not become
    "husbandrying", so a word tagged as any other part of speech only takes a
    plural "s".
    """
    src, tgt = source.lower(), target.lower()
    if " " in tgt or len(tgt) < 3:
        return target
    if pos in (None, "v"):
        if src.endswith("ing") and not tgt.endswith("ing"):
            stem = tgt[:-1] if tgt.endswith("e") else tgt
            if _needs_consonant_doubling(stem):
                stem += stem[-1]
            return stem + "ing"
        if src.endswith("ed") and not tgt.endswith(("ed", "ing")):
            stem = tgt[:-1] if tgt.endswith("e") else tgt
            if _needs_consonant_doubling(stem):
                stem += stem[-1]
            return stem + "ed"
    if src.endswith("s") and not src.endswith(("ss", "us", "is")) and not tgt.endswith("s"):
        return tgt + "s"
    return target


def _record(changes: list[Change], transform: str, source: str, target: str) -> None:
    for change in changes:
        if change.transform == transform and change.source == source and change.target == target:
            change.count += 1
            return
    changes.append(Change(transform=transform, source=source, target=target))


class PhraseSubstitution(Transform):
    """Replace phrases from a mapping, preserving case and optional removal."""

    def __init__(
        self,
        name: str,
        mapping: dict[str, str],
        rate: float = 1.0,
        unique_targets: bool = True,
    ) -> None:
        super().__init__(rate)
        self.name = name
        # Vocabulary swaps legitimately recur ("use" appears many times);
        # register rewrites of discourse markers must not.
        self.unique_targets = unique_targets
        self.mapping = {key.lower(): value for key, value in mapping.items()}
        alternatives = sorted(self.mapping, key=len, reverse=True)
        pattern = "|".join(re.escape(item) for item in alternatives)
        self.regex = re.compile(rf"(?<![A-Za-z0-9])({pattern})(?![A-Za-z0-9])", re.IGNORECASE)

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        matches = list(self.regex.finditer(text))
        chosen = set(take(len(matches), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        used_targets: set[str] = set()
        seen_sources: set[str] = set()
        for index, match in enumerate(matches):
            if index not in chosen:
                continue
            source = match.group(1)
            # If the text repeats a phrase ("Furthermore, ..." twice), only the
            # first occurrence is rewritten. Rewriting every copy is precisely
            # what leaves a page peppered with "Also," and looks mechanical.
            source_key = source.lower()
            if source_key in seen_sources:
                continue
            seen_sources.add(source_key)
            target = self.mapping.get(source.lower(), source)
            if target:
                target = preserve_case(source, target)
            # Different source phrases often share one replacement
            # ("furthermore"/"moreover"/"in addition" -> "also"). Repeating that
            # replacement throughout a document is the loudest tell of a
            # machine rewrite, so each distinct replacement is used at most once
            # and later occurrences are left alone.
            if self.unique_targets and target and target.lower() in used_targets:
                continue
            if self.unique_targets and target:
                used_targets.add(target.lower())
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
            span
            for span in spans
            if self.lexicon.candidates(span.text)
            and not is_probable_proper_noun(text, span.start, span.text)
        ]
        # Indices address the candidate list, not the word list. Mixing the two
        # meant a substitution was only applied when a random candidate index
        # happened to equal the word's position in the sentence.
        chosen = set(take(len(candidates), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        seen_sources: set[str] = set()
        for index, span in enumerate(candidates):
            if index not in chosen:
                continue
            # Never rewrite the same word twice in one pass; repeated swaps read
            # like a thesaurus was applied mechanically.
            if span.text.lower() in seen_sources:
                continue
            target = self.lexicon.choose(span.text, rng)
            if not target:
                continue
            # Carry the source inflection over to the target: "initiatives" ->
            # "efforts", "learning" -> "learning". This avoids "manys",
            # "differents" and "learn".
            target = preserve_inflection(span.text, target)
            # Skip swaps that only change inflection ("significant" -> "significants"
            # or a stem match), which read as errors rather than rewrites.
            if target.lower().rstrip("s") == span.text.lower().rstrip("s"):
                continue
            seen_sources.add(span.text.lower())
            target = preserve_case(span.text, target)
            replacements.append((span.start, span.end, target))
            _record(changes, self.name, span.text, target)
        return TransformResult(replace_spans(text, replacements), changes)


class PosSynonymSubstitution(Transform):
    """Swap modifier words for WordNet synonyms of the *same part of speech*.

    Unlike :class:`LexicalSubstitution`, which draws on a hand-checked rewrite
    lexicon, this widens coverage using NLTK WordNet. WordNet synonymy alone
    cannot tell which sense of a word is meant, and a wrong-sense swap of a
    clause's core changes meaning ("reduce the risk" -> "trim the risk", "a
    holistic approach" -> "a holistic attack"). So only adjectives and adverbs
    are substituted: a modifier changes register, not the proposition, and the
    verbs and nouns that carry the meaning are left to the checked lexicon. It
    is a no-op when WordNet is not installed.
    """

    name = "pos_synonym"

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        from ai_engine.synonyms import dominant_pos, synonym_candidates, tag_positions

        # Read each candidate's part of speech from its in-context usage when a
        # spaCy model is present; otherwise fall back to WordNet's dominant
        # sense so the adjective/adverb policy still applies.
        positions = tag_positions(text)
        spans = [
            span
            for span in word_spans(text)
            if len(span.text) > 4
            and span.text.isalpha()
            and span.text.lower() not in FUNCTION_WORDS
            and not is_probable_proper_noun(text, span.start, span.text)
        ]
        chosen = set(take(len(spans), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        seen_sources: set[str] = set()
        for index, span in enumerate(spans):
            if index not in chosen:
                continue
            if span.text.lower() in seen_sources:
                continue
            pos = positions.get(span.start) if positions else None
            if pos is None:
                pos = dominant_pos(span.text)
            if pos not in _MODIFIER_POS:
                continue
            options = synonym_candidates(span.text, pos=pos)
            if not options:
                continue
            option = rng.choice(options)
            # Modifiers do not inflect, so the part of speech is passed through
            # to keep preserve_inflection from bolting a verb ending onto an
            # adjective or adverb.
            target = preserve_inflection(span.text, option, pos)
            if target.lower().rstrip("s") == span.text.lower().rstrip("s"):
                continue
            seen_sources.add(span.text.lower())
            target = preserve_case(span.text, target)
            replacements.append((span.start, span.end, target))
            _record(changes, self.name, span.text, target)
        if not replacements:
            return TransformResult(text, [])
        return TransformResult(replace_spans(text, replacements), changes)


class WordinessReduction(Transform):
    """Trim redundant word pairs and empty intensifiers, keeping every fact."""

    name = "wordiness"

    REDUNDANT_PAIRS = {
        "absolutely essential": "essential",
        "advance planning": "planning",
        "basic fundamentals": "fundamentals",
        "brief summary": "summary",
        "close proximity": "proximity",
        "completely eliminate": "eliminate",
        "currently existing": "existing",
        "end result": "result",
        "final outcome": "outcome",
        "future plans": "plans",
        "past history": "history",
        "personal opinion": "opinion",
        "plan ahead": "plan",
        "postpone until later": "postpone",
        "revert back": "revert",
        "very unique": "unique",
        "widely used by many people": "widely used",
    }

    def __init__(self, rate: float = 1.0) -> None:
        super().__init__(rate)
        pattern = "|".join(re.escape(key) for key in sorted(self.REDUNDANT_PAIRS, key=len, reverse=True))
        self.regex = re.compile(rf"\b({pattern})\b", re.IGNORECASE)

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for match in self.regex.finditer(text):
            source = match.group(1)
            target = self.REDUNDANT_PAIRS[source.lower()]
            target = preserve_case(source, target)
            replacements.append((match.start(1), match.end(1), target))
            _record(changes, self.name, source, target)
        if not replacements:
            return TransformResult(text, [])
        return TransformResult(normalize_spacing(replace_spans(text, replacements)), changes)


class MarkerCleanup(Transform):
    """Collapse stacked sentence openers such as "Plus, especially, mitigation".

    Stacking happens when a phrase map rewrites the source marker and a later
    vocabulary pass rewrites the replacement. One opener per sentence is enough;
    the second is dropped deterministically.
    """

    name = "marker_cleanup"
    MARKERS = (
        "also", "plus", "moreover", "furthermore", "in addition", "notably",
        "especially", "still", "even so", "that said", "however", "so", "thus",
        "therefore", "consequently", "keep in mind", "the point is", "it is notable",
    )

    def __init__(self) -> None:
        super().__init__(1.0)
        pattern = "|".join(re.escape(marker) for marker in sorted(self.MARKERS, key=len, reverse=True))
        self.regex = re.compile(
            rf"(?i)(^|[.!?]\s+)({pattern}),\s+({pattern}),\s+", re.MULTILINE
        )

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        changes: list[Change] = []
        previous = None
        current = text
        while previous != current:
            previous = current

            def _replace(match: re.Match[str]) -> str:
                _record(changes, self.name, match.group(0).strip(), match.group(2) + ",")
                return f"{match.group(1)}{match.group(2)}, "

            current = self.regex.sub(_replace, current)
        return TransformResult(current, changes)


class ArticleAgreement(Transform):
    """Fix "a/an" and a/an agreement after a word is substituted.

    Lexical substitution can leave "a issue" or "an user" behind. Grammatical
    errors like that are exactly what makes automated rewriting detectable, so
    they are repaired deterministically after the swap.
    """

    name = "article_agreement"
    PATTERN = re.compile(r"\b(a|an|A|An)\s+([A-Za-z][\w'’-]*)", re.UNICODE)
    VOWEL_SOUND_EXCEPTIONS = {
        "user", "users", "university", "unique", "uniform", "union", "united",
        "universal", "useful", "usual", "usually", "european", "one", "once",
        "ubiquitous", "utensil", "eulogy", "ewe",
    }
    CONSONANT_SOUND_EXCEPTIONS = {
        "hour", "hours", "honest", "honestly", "honour", "honor", "heir",
        "x-ray", "mba", "faq", "sos",
    }

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for match in self.PATTERN.finditer(text):
            article, word = match.group(1), match.group(2)
            lower = word.lower()
            needs_an = lower[0] in "aeiou"
            if lower in self.VOWEL_SOUND_EXCEPTIONS or lower.split("-")[0] in self.VOWEL_SOUND_EXCEPTIONS:
                needs_an = False
            if lower in self.CONSONANT_SOUND_EXCEPTIONS:
                needs_an = True
            expected = "an" if needs_an else "a"
            if article.lower() == expected:
                continue
            replacement = expected.capitalize() if article[:1].isupper() else expected
            replacements.append((match.start(1), match.end(1), replacement))
            _record(changes, self.name, f"{article} {word}", f"{replacement} {word}")
        if not replacements:
            return TransformResult(text, [])
        return TransformResult(replace_spans(text, replacements), changes)


class Contraction(PhraseSubstitution):
    def __init__(self, mapping: dict[str, str], rate: float) -> None:
        super().__init__("contraction", mapping, rate)


class SentenceRestructure(Transform):
    """Lead with the surrounding clause instead of the subject.

    Applied to long declarative sentences, this is the difference between
    "paraphrase" and merely swapping words: the sentence's shape changes while
    every content word, citation and number is preserved.
    """

    name = "sentence_restructure"
    CONJUNCTIONS = (" but ", " because ", " although ", " while ", " whereas ")

    def __init__(self, rate: float, min_words: int = 12) -> None:
        super().__init__(rate)
        self.min_words = min_words

    def _restructure(self, sentence: str) -> str | None:
        body = sentence.rstrip()
        terminal = body[-1] if body and body[-1] in ".!?" else ""
        if terminal:
            body = body[:-1]
        lowered = body.lower()
        for conjunction in self.CONJUNCTIONS:
            index = lowered.find(conjunction)
            if index == -1:
                continue
            head = body[:index].strip().rstrip(",;:")
            tail = body[index + len(conjunction):].strip()
            if len(head.split()) < 4 or len(tail.split()) < 4:
                continue
            if not tail[:1].isalpha():
                continue
            # "X but Y" -> "Although X, Y" keeps the causal/concessive link.
            marker = {" but ": "Although ", " because ": "Because ", " although ": "Although ",
                      " while ": "While ", " whereas ": "Whereas "}[conjunction]
            head_lower = head[:1].lower() + head[1:]
            return f"{marker}{head_lower}, {tail}{terminal or '.'}"
        return None

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = sentence_spans(text)
        eligible = [span for span in spans if len(span.text.split()) >= self.min_words]
        chosen = set(take(len(eligible), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index, span in enumerate(eligible):
            if index not in chosen:
                continue
            candidate = self._restructure(span.text)
            if not candidate:
                continue
            replacements.append((span.start, span.end, candidate))
            _record(changes, self.name, span.text, candidate)
        return TransformResult(replace_spans(text, replacements), changes)


class SentenceMerge(Transform):
    """Join short adjacent sentences to give text a smoother flow."""

    name = "sentence_merge"
    LINKERS = (" and ", " — ")
    MARKER_OPENERS = (
        "also", "still", "even so", "that said", "however", "moreover",
        "furthermore", "notably", "consequently", "plus", "so", "thus",
        "therefore", "in addition", "especially", "keep in mind", "the point is",
    )

    def _starts_with_marker(self, sentence: str) -> bool:
        return sentence.lower().lstrip().startswith(self.MARKER_OPENERS)

    def __init__(self, rate: float, max_words: int = 12, min_words: int = 3) -> None:
        super().__init__(rate)
        self.max_words = max_words
        self.min_words = min_words

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = sentence_spans(text)
        pairs: list[tuple[Span, Span]] = []
        index = 0
        while index < len(spans) - 1:
            left, right = spans[index], spans[index + 1]
            gap = text[left.end:right.start]
            if (
                gap in {" ", "\n"}
                and self.min_words <= len(left.text.split()) <= self.max_words
                and self.min_words <= len(right.text.split()) <= self.max_words
                and not self._starts_with_marker(left.text)
                and not self._starts_with_marker(right.text)
            ):
                pairs.append((left, right))
                index += 2
                continue
            index += 1
        chosen = set(take(len(pairs), self.rate, rng))
        replacements: list[tuple[int, int, str]] = []
        changes: list[Change] = []
        for index, (left, right) in enumerate(pairs):
            if index not in chosen:
                continue
            linking = rng.choice(self.LINKERS)
            right_text = right.text[:1].lower() + right.text[1:]
            if linking == " and ":
                merged = f"{left.text.rstrip('.?!')}{linking}{right_text}"
            elif linking == " — ":
                # Keep the left sentence's terminal punctuation: "done. — they".
                merged = f"{left.text} {linking.strip()} {right_text}"
            else:
                merged = f"{left.text.rstrip('.?!')}{linking}{right_text}"
            replacements.append((left.start, right.end, merged))
            _record(changes, self.name, f"{left.text} {right.text}", merged)
        return TransformResult(replace_spans(text, replacements), changes)


class SentenceSplit(Transform):
    """Split overlong sentences at coordinating conjunctions or semicolons."""

    name = "sentence_split"
    DELIMITERS = ("; ", ", and ", ", but ", ", so ", ", yet ")

    def __init__(self, rate: float, min_words: int = 22) -> None:
        super().__init__(rate)
        self.min_words = min_words

    # A serial list ("ecosystems, economies, public health, and the daily lives")
    # must not be cut at its final ", and": that yields a fragment.
    def _in_serial_list(self, sentence: str, index: int) -> bool:
        """True when the split point sits inside a comma-separated list.

        "ecosystems, economies, public health, and the daily lives" is one noun
        phrase: cutting before "the daily lives" leaves a fragment. Only split at
        ", and" when a genuine subject + verb follows it.
        """
        # The split index points at the comma itself (", and ...").
        if sentence[index:index + 1] != ",":
            return False
        # Split only when a genuine subject + verb follows the conjunction.
        if _comma_conjunction_index(sentence) == index:
            return False
        return not _has_independent_clause(sentence, index)

    def _has_clause(self, text: str) -> bool:
        tokens = text.split()
        if len(tokens) < 4:
            return False
        verbs = {
            "is", "are", "was", "were", "has", "have", "had", "can", "could", "will",
            "would", "should", "may", "might", "must", "do", "does", "did", "play",
            "plays", "affect", "affects", "make", "makes", "provide", "provides",
            "include", "includes", "shows", "show", "remains", "remain", "leads",
            "lead", "helps", "help", "requires", "require", "means", "mean",
        }
        lowered = {token.strip(",.;:").lower() for token in tokens}
        if lowered & verbs:
            return True
        return any(token.strip(",.;:").lower().endswith(("ed", "es", "s")) for token in tokens[1:])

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
                right_text = sentence[index + len(delimiter):].strip()
                if self._in_serial_list(sentence, index):
                    start = index + 1
                    continue
                if not self._has_clause(right_text):
                    start = index + 1
                    continue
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
    # Markers already present in the text, plus common sentence adverbs. A
    # second marker produces lines like "Even so, so, the institution ...".
    EXISTING = (
        "also,", "still,", "even so,", "that said,", "at the same time,", "however,",
        "moreover,", "furthermore,", "notably,", "consequently,", "plus,", "so,",
        "thus,", "therefore,", "in addition,", "especially,", "because ", "although ",
    )

    def _already_marked(self, sentence: str) -> bool:
        lowered = sentence.lower().lstrip()
        if lowered.startswith(self.EXISTING):
            return True
        head = lowered.split(",")[0]
        return head.startswith(("in ", "for ", "with ", "to ", "because", "although", "while"))

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = sentence_spans(text)
        eligible = [
            span
            for index, span in enumerate(spans)
            if index > 0
            and not self._already_marked(span.text)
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

    OPENING_ADVERBS = {
        "also", "however", "moreover", "furthermore", "notably", "still", "so",
        "plus", "yet", "additionally", "even", "that", "consequently", "thus",
    }

    def _already_framed(self, sentence: str) -> bool:
        words = sentence.split()
        if not words:
            return True
        first = words[0].strip(",;:").lower()
        if first in self.OPENING_ADVERBS:
            return True
        # "In practical terms, ..." / "Seen in context, ..." style openers.
        head, _, rest = sentence.partition(",")
        return len(head.split()) <= 4 and rest.strip() != ""

    def apply(self, text: str, rng: random.Random) -> TransformResult:
        spans = sentence_spans(text)
        eligible = [
            span
            for index, span in enumerate(spans)
            if index > 0
            and len(span.text.split()) >= 8
            and span.text[:1].isupper()
            and not self._already_framed(span.text)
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