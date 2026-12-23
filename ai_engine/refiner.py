"""Measured rewriting: keep only the edits that make a text read less like AI.

The rule-based writer swaps every stock phrase it knows and hopes for the best.
Many of those swaps do nothing for the detector and some make its score worse.
This module goes sentence by sentence instead. It lists every wording that fits,
asks the detector what each one is worth in its surroundings, and applies the
ones that help. An edit is dropped when it adds a grammar problem.

The wordings are hand-checked rules, never free generation, so names, numbers,
citations and quotations stay as they are. The measure is this project's own
detector; other detectors can disagree.
"""

from __future__ import annotations

import random
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from ai_engine import plain_wording as plain
from ai_engine.config import WritingConfig
from ai_engine.engine import WritingEngine
from ai_engine.paraphrasing import _cased, find_offers
from ai_engine.proofreader import find_issues
from ai_engine.textutils import Span, normalize_spacing, sentence_spans
from ai_engine.transforms import (
    _CAPITAL_NEXT,
    _CAPITAL_NEXT_RE,
    ArticleAgreement,
    Contraction,
    PhraseSubstitution,
    SentenceRestructure,
    SentenceSplit,
    has_finite_verb,
    lower_opening,
    replace_spans,
)

MIN_GAIN = 0.02  # smaller differences are noise
CONTEXT_WORDS = 45  # the transformer needs surroundings to judge a sentence
SIMPLE_REPEAT = 2  # one replacement may appear this often per 300 words
PASSES = 3

_STRUCTURAL = re.compile(r"^\s*(?:[#>|*•-]|\d+[.)]\s)")
_QUOTED = re.compile(r"“[^”\n]*”|\"[^\"\n]*\"")
_PAST = re.compile(r"\b(?:was|were|had|did|said|went|became|began|found|made|took|came|gave|[a-z]{3,}ed)\b")
_PRESENT = re.compile(r"\b(?:is|are|has|have|does|do|can|will|may|[a-z]{3,}(?:izes|ises|ates|ows|ides|ires|elps|akes|eads|ives|ays))\b")


# Openers that already link back, or that start a clause of their own.
_NOT_JOINED = ("however", "also", "so ", "but ", "and ", "yet ", "or ", "this ", "as ", "when ", "while ", "if ", "after ", "before ",
               "although ", "though ", "that said", "what is more", "what's more", "plus", "all in all", "on top of", "over ", "because ", "since ", "then ", "even ", "still", "instead", "for ", "in ", "to ", "with ")

# Swaps of one everyday word for another. They can move a score, but the text gains nothing.
_POINTLESS = frozenset({
    "often", "someone", "anyone", "everyone", "began", "begin", "begins", "beginning", "perhaps", "want", "wants", "believe", "many",
    "finally,", "that", "current", "argued", "following",
})

_COMMON = frozenset({"that", "this", "with", "from", "have", "been", "more", "than", "also", "which", "they", "their", "them", "what", "when", "will"})

# Correct, but they sound stiff or are stock AI wording themselves.
_NEVER = frozenset({"furthermore,", "moreover,", "additionally,"})
_STIFF = frozenset({"the manner in which", "owing to", "consequently,", "nonetheless,", "nevertheless,", "conversely,"})


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    text: str
    kind: str


@dataclass
class Refined:
    text: str
    edits: int = 0
    checked: int = 0
    finished: bool = True
    kinds: Counter = field(default_factory=Counter)
    sentences: list[str] = field(default_factory=list)


class Refiner:
    """``measure`` maps a passage to a number that is higher the more it reads as AI."""

    def __init__(self, engine: WritingEngine, measure: Callable[[str], float]) -> None:
        self.engine = engine
        self.measure = measure
        self._maps: dict[str, list[PhraseSubstitution]] = {}

    # -- candidate edits ---------------------------------------------------------
    def _mappings(self, register: str) -> list[PhraseSubstitution]:
        if register not in self._maps:
            engine = self.engine
            words = {source: target for source, target in engine.registers[register].items() if source != "also"}
            tables = [("plain", engine.plain_phrases), ("register", words), ("condense", engine.condensations)]
            if register in {"simple", "casual"}:
                tables.append(("words", engine.lexicon_variants[register]))
            self._maps[register] = [PhraseSubstitution(name, table, 1.0, False) for name, table in tables]
            if register != "formal":
                self._maps[register].append(Contraction(engine.contractions, 1.0))
        return self._maps[register]

    def _wordings(self, sentence: str, register: str) -> Iterator[Edit]:
        informal = register in {"simple", "casual"}
        for rule in plain.PLAIN:
            for match in rule.pattern.finditer(sentence):
                if not rule.fits(sentence, match):
                    continue
                if register == "formal":
                    options = rule.formal
                else:
                    options = rule.neutral + rule.formal + (rule.simple if informal else ())
                for option in dict.fromkeys(options):
                    yield Edit(match.start(), match.end(), _cased(match.group(), option), "wording")
        for offer in find_offers(sentence, register):
            for option in offer.options if register == "formal" else offer.everything:
                yield Edit(offer.start, offer.end, option, "wording")
        for table in self._mappings(register):
            for match in table.regex.finditer(sentence):
                if not table._fits(sentence, match):
                    continue
                target = table.mapping[match.group(1).lower()]
                if target:
                    yield Edit(match.start(1), match.end(1), _cased(match.group(1), target), "wording")
                else:
                    yield Edit(*table._removal(sentence, match.start(1), match.end(1)), "removed")

    def _shapes(self, sentence: str, register: str) -> Iterator[Edit]:
        for source, options, casual in plain.OPENERS:
            if sentence.startswith(source + " "):
                rest = sentence[len(source) + 1:]
                for option in options + (() if register == "formal" else casual):
                    if not option:
                        yield Edit(0, len(source) + 1, _CAPITAL_NEXT, "opener")
                    elif option.endswith(","):
                        yield Edit(0, len(source), option, "opener")
                    elif lower_opening(rest):  # "But" and "So" run on into the sentence
                        yield Edit(0, len(source) + 2, f"{option} {(lower_opening(rest) or rest)[:1]}", "opener")
        for pattern, build, formal in plain.CONSTRUCTIONS:
            if formal or register != "formal":
                for match in pattern.finditer(sentence):
                    yield Edit(match.start(), match.end(), _cased(match.group(), build(match)), "phrase")
        for match in plain.SERIAL.finditer(sentence):
            if not has_finite_verb(sentence[match.end():]) or sentence.count(",") >= 2:
                yield Edit(match.start(), match.start(2), match.group(1) + " ", "comma")
        result = list(plain.RESULT_RE.finditer(sentence))
        if len(result) == 1 and ", which" not in sentence and not re.search(r"\w+ing\b[^,]*$", sentence[:result[0].start()]):
            match = result[0]
            before = sentence[:match.start()]
            present, past = plain.RESULTS[match.group(1)]
            was = bool(_PAST.search(before))
            if (was != bool(_PRESENT.search(before)) or not was) and not re.search(r", and \w+ing\b", sentence):
                verb = past if _PAST.search(before) else present
                if verb.endswith("sure") and not sentence[match.end():].startswith(" that"):
                    verb += " that" if has_finite_verb(sentence[match.end():]) else " of"
                if not verb.endswith(" of"):
                    yield Edit(match.start(), match.end(), f", which {verb}", "clause")
        yield from self._turns(sentence)
        for transform in (SentenceSplit(1.0, min_words=14), SentenceRestructure(1.0, min_words=9)):
            changed = transform.apply(sentence, random.Random(0)).text
            if changed != sentence:
                yield Edit(0, len(sentence), changed, "sentence")

    @staticmethod
    def _turns(sentence: str) -> Iterator[Edit]:
        """Say a contrast or an example the other way round."""
        words = len(sentence.split())
        if not sentence.endswith(".") or '"' in sentence:
            return
        match = re.match(r"(?:While|Although|Though|Even though) ([^,;:]+), ([^;:]+)$", sentence)
        if match and not re.match(r"[a-z]+ing\b", match[1]) and has_finite_verb(match[1]) and has_finite_verb(match[2]) and " but " not in sentence:
            rest = lower_opening(match[2])
            if rest:
                yield Edit(0, len(sentence), f"{match[1][:1].upper()}{match[1][1:]}, but {rest}", "sentence")
        for opener, closer in (("However, ", "though"), ("For example, ", "for example"), ("For instance, ", "for example")):
            if sentence.startswith(opener) and words <= 18 and sentence.count(",") == 1 and " but " not in sentence:
                rest = sentence[len(opener):-1]
                yield Edit(0, len(sentence), f"{rest[:1].upper()}{rest[1:]}, {closer}.", "sentence")

    def _joins(self, left: str, right: str) -> Iterator[str]:
        """Ways to run a sentence into the next one."""
        words = len(left.split()) + len(right.split())
        if not left.endswith(".") or words > 34 or len(left.split()) < 3 or ";" in left + right:
            return
        if right.lstrip()[:1] in "\"“'‘(":
            return
        joined = f"{left} {right}"
        match = plain.WHICH_RE.match(joined, len(left) - 1)
        if match and ", which" not in left:
            yield f"{left[:-1]}, which {joined[match.end():]}"
        opening = lower_opening(right)
        if opening and right.endswith(".") and not right.lower().startswith(_NOT_JOINED):
            if plain.PRONOUN_START.match(right) and " and " not in left:
                yield f"{left[:-1]} and {opening}"
            yield f"{left[:-1]}; {opening}"

    # -- applying them -----------------------------------------------------------
    @staticmethod
    def _apply(sentence: str, edits: list[Edit]) -> str:
        text = replace_spans(sentence, [(edit.start, edit.end, edit.text) for edit in edits])
        text = _CAPITAL_NEXT_RE.sub(lambda match: match.group(1).upper(), text)
        return normalize_spacing(ArticleAgreement().apply(text, random.Random(0)).text)

    @staticmethod
    def _errors(text: str) -> int:
        return sum(issue.severity == "error" for issue in find_issues(text, style=False))

    @staticmethod
    def _repeats(sentence: str, edit: Edit) -> bool:
        """Whether the new wording uses a word the sentence already has ("produce ... producing")."""
        rest = f"{sentence[:edit.start]} {sentence[edit.end:]}".lower()
        old = sentence[edit.start:edit.end].lower()
        stems = [word[:max(4, len(word) - 3)] for word in re.findall(r"[a-z]{4,}", edit.text.lower()) if word not in _COMMON]
        return any(stem not in old and re.search(rf"\b{stem}", rest) for stem in stems)

    def _sound(self, before: str, after: str) -> bool:
        if re.search(r"\b(\w+) \1\b", after, re.IGNORECASE) and not re.search(r"\b(\w+) \1\b", before, re.IGNORECASE):
            return False
        return self._errors(after) <= self._errors(before)

    def _context(self, sentences: list[str], index: int) -> tuple[str, str]:
        """Text around a sentence, so that it is judged in its place."""
        left, right, low, high = [], [], index - 1, index + 1
        while len(" ".join([*left, sentences[index], *right]).split()) < CONTEXT_WORDS and (low >= 0 or high < len(sentences)):
            if low >= 0:
                left.insert(0, sentences[low])
                low -= 1
            if high < len(sentences):
                right.append(sentences[high])
                high += 1
        return " ".join(left), " ".join(right)

    def refine(self, text: str, config: WritingConfig, only: set[int] | None = None, budget: float = 30.0,
               good_enough: Callable[[str], bool] | None = None, spans: list[Span] | None = None) -> Refined:
        """Improve ``text`` for up to ``budget`` seconds.

        ``only`` limits it to some sentences, numbered as in ``spans`` (the
        text's own sentences by default). Those stay separate, so the caller can
        match ``Refined.sentences`` to what it asked for.
        """
        register = str(config.policy()["register"])
        deadline = time.monotonic() + budget
        outcome = Refined(text)
        spans = sentence_spans(text) if spans is None else spans
        sentences = [span.text for span in spans]
        gaps = [text[left.end:right.start] for left, right in zip(spans, spans[1:], strict=False)]
        if not sentences:
            return outcome
        head, tail = text[:spans[0].start], text[spans[-1].end:]
        allowed = [only is None or index in only for index in range(len(spans))]
        locked = [bool(_STRUCTURAL.match(sentence)) for sentence in sentences]
        limit = SIMPLE_REPEAT * max(1, round(len(text.split()) / 300))
        used: Counter[str] = Counter()
        written: list[set[str]] = [set() for _ in sentences]  # wording put in earlier is final
        joins_left = 0 if only is not None else max(1, len(text.split()) // 60)
        semicolons_left = max(1, len(text.split()) // 180)

        def assemble() -> str:
            pieces = [head]
            for index, sentence in enumerate(sentences):
                pieces += [sentence, gaps[index] if index < len(gaps) else ""]
            return "".join(pieces) + tail

        for _ in range(PASSES):
            changed = False
            index = 0
            while index < len(sentences):
                if time.monotonic() > deadline:
                    outcome.finished = False
                    break
                sentence = sentences[index]
                if locked[index] or not allowed[index] or len(sentence.split()) < 3:
                    index += 1
                    continue
                left, right = self._context(sentences, index)

                def value(candidate: str, left: str = left, right: str = right) -> float:
                    outcome.checked += 1
                    return self.measure(f"{left} {candidate} {right}".strip())

                base = value(sentence)
                protected = self.engine._protected_spans(sentence, config) + [m.span() for m in _QUOTED.finditer(sentence)]
                rated: list[tuple[float, Edit]] = []
                seen: set[tuple[int, int, str]] = set()
                for edit in [*self._wordings(sentence, register), *self._shapes(sentence, register)]:
                    key = (edit.start, edit.end, edit.text)
                    small = edit.kind != "sentence"
                    wording = edit.text.lower()
                    if wording in _NEVER or register != "formal" and wording in _STIFF:
                        continue
                    if key in seen or sentence[edit.start:edit.end] == edit.text or used[edit.text.lower()] >= limit and small:
                        continue
                    seen.add(key)
                    source = sentence[edit.start:edit.end].lower()
                    if source in _POINTLESS or edit.text.endswith("n't") and sentence.startswith(" only", edit.end):
                        continue
                    if edit.kind == "wording" and self._repeats(sentence, edit):
                        continue
                    if small and any(source in done or done in source for done in written[index]):
                        continue
                    if small and any(edit.start < stop and start < edit.end for start, stop in protected):
                        continue
                    gain = base - value(self._apply(sentence, [edit]))
                    if gain > MIN_GAIN:
                        rated.append((gain, edit))
                rated.sort(key=lambda item: -item[0])
                best, best_value, applied = sentence, base, []
                for _, edit in rated:
                    if any(edit.start < other.end and other.start < edit.end for other in applied):
                        continue
                    trial = self._apply(sentence, [*applied, edit])
                    trial_value = value(trial) if applied else base - rated[0][0]
                    if trial_value < best_value - MIN_GAIN / 2 and self._sound(sentence, trial):
                        best, best_value = trial, trial_value
                        applied.append(edit)
                for edit in applied:
                    outcome.kinds[edit.kind] += 1
                    outcome.edits += 1
                    if edit.kind != "sentence":
                        used[edit.text.lower()] += 1
                    if edit.kind == "wording":
                        written[index].add(edit.text.lower())
                if applied:
                    sentences[index] = best
                    changed = True
                # Joining changes the rhythm, which wording alone cannot.
                following = index + 1
                if joins_left and following < len(sentences) and gaps[index] == " " and allowed[following] and not locked[following]:
                    left, right = self._context(sentences, index)
                    after = sentences[following]
                    rest = right.removeprefix(after).strip()
                    apart = self.measure(f"{left} {sentences[index]} {after} {rest}".strip())
                    options = [
                        (self.measure(f"{left} {joined} {rest}".strip()), joined)
                        for joined in self._joins(sentences[index], after)
                        if semicolons_left or "; " not in joined
                    ]
                    options = [item for item in options if item[0] < apart - 2 * MIN_GAIN and self._sound(f"{sentences[index]} {after}", item[1])]
                    if options:
                        joined = min(options)[1]
                        semicolons_left -= "; " in joined
                        joins_left -= 1
                        sentences[index:following + 1] = [joined]
                        written[index] |= written.pop(following)
                        del gaps[index], allowed[following], locked[following]
                        outcome.edits += 1
                        outcome.kinds["joined"] += 1
                        changed = True
                index += 1
            if not changed or not outcome.finished or (good_enough and good_enough(assemble())):
                break
        outcome.text, outcome.sentences = assemble(), sentences
        return outcome


def detector_measure(detector) -> Callable[[str], float]:
    """The built-in models' combined log-odds, or the plain score when they are not in use."""
    measure = getattr(detector, "log_odds", None)
    return measure if measure else detector.score
