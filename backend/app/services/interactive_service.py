"""The Paraphraser: a rewrite plus word-level tokens the reader can click.

Every changed run carries its original wording and the alternatives that fit
that sentence, so a reader can undo or swap one phrase without another rewrite.
"""

from __future__ import annotations

import difflib
import re

from ai_engine.config import RewriteLevel, WritingMode
from ai_engine.paraphrasing import Offer, find_offers
from backend.app.schemas.models import InteractiveParaphraseRequest
from backend.app.services.model_service import get_engine
from backend.app.services.writing_service import write

# Paraphraser button -> (engine mode, how much of the everyday wording to change).
# Journal and literature review stay conservative on purpose.
MODES: dict[str, tuple[str, float]] = {
    "Standard": ("paraphrase", 0.6),
    "Fluency": ("flowing", 0.35),
    "Natural": ("standard", 0.55),
    "Formal": ("formal", 0.6),
    "Academic": ("academic", 0.6),
    "Simple": ("simple", 0.8),
    "Creative": ("free", 0.9),
    "Expand": ("expand", 0.4),
    "Shorten": ("shorten", 0.3),
    "Custom": ("paraphrase", 0.6),
    "Humanize": ("human_written", 0.5),
    "Journal": ("journal", 0.0),
    "Critical Literature Review": ("literature_review", 0.0),
}
# Rewrite strength 1-4 -> engine level and multiplier for the everyday wording.
STRENGTH = {1: ("quality", 0.5), 2: ("balanced", 1.0), 3: ("max", 1.35), 4: ("max", 1.8)}

COMPARED = ("Standard", "Fluency", "Formal", "Creative")

_TOKEN = re.compile(r"\w+(?:['’-]\w+)*|[^\w\s]")
_LETTER = re.compile(r"[A-Za-z0-9]")
# Above this size only paragraphs are compared, never the whole text at once.
_MAX_COMPARE = 6_000


def _words(text: str) -> int:
    return len(text.split())


def _blocks(source: str, output: str) -> list[tuple[int, int, int, int]]:
    """Changed runs as (source start, source end, output start, output end)."""
    left = [(match.group(), match.start(), match.end()) for match in _TOKEN.finditer(source)]
    right = [(match.group(), match.start(), match.end()) for match in _TOKEN.finditer(output)]
    matcher = difflib.SequenceMatcher(None, [item[0] for item in left], [item[0] for item in right], autojunk=False)
    runs: list[list[int]] = []
    alone = {(offer.start, offer.end) for offer in find_offers(source)}
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        # "allow everyone to" -> "let everyone" is one change. Undoing only half
        # of it would leave broken grammar, so a word that only appeared or only
        # disappeared is joined to a change just beside it in the same sentence.
        last = runs[-1] if runs else None
        gap = [item[0] for item in left[last[1]:i1]] if last else []
        one_sided = i1 == i2 or j1 == j2 or (last is not None and (last[0] == last[1] or last[2] == last[3]))
        if last is not None and one_sided and len(gap) <= 2 and not set(gap) & set(".!?;:"):
            last[1], last[3] = i2, j2
        elif i2 - i1 == j2 - j1 > 1 and all(left[index][1:] in alone for index in range(i1, i2)):
            # Neighbouring words that were each swapped can each be undone.
            runs += [[i1 + step, i1 + step + 1, j1 + step, j1 + step + 1] for step in range(i2 - i1)]
        else:
            runs.append([i1, i2, j1, j2])
    blocks = []
    for i1, i2, j1, j2 in runs:
        if j1 == j2 or i1 == i2:
            # A pure removal or insertion. Attach it to the next word (or the
            # previous one at the end) so it can still be seen and undone.
            if i2 < len(left) and j2 < len(right):
                i2, j2 = i2 + 1, j2 + 1
            elif i1 > 0 and j1 > 0:
                i1, j1 = i1 - 1, j1 - 1
            else:
                continue
        blocks.append((left[i1][1], left[i2 - 1][2], right[j1][1], right[j2 - 1][2]))
    return blocks


def _paragraph_pairs(source: str, output: str) -> list[tuple[int, str, int, str]] | None:
    """Matching lines with their positions, or None when the layout changed."""
    def lines(text: str) -> list[tuple[int, str]]:
        return [(match.start(), match.group()) for match in re.finditer(r"[^\n]+", text) if match.group().strip()]

    left, right = lines(source), lines(output)
    if len(left) != len(right):
        return None
    return [(a, first, b, second) for (a, first), (b, second) in zip(left, right, strict=True)]


def _changes(source: str, output: str) -> list[tuple[int, int, int, int]] | None:
    pairs = _paragraph_pairs(source, output)
    if pairs is None:
        if len(source) > _MAX_COMPARE * 8:
            return None
        return _blocks(source, output)
    found = []
    for a, first, b, second in pairs:
        if first != second:
            found += [(a + i1, a + i2, b + j1, b + j2) for i1, i2, j1, j2 in _blocks(first, second)]
    return found


def _widen(source: str, output: str, block: tuple[int, int, int, int], offers: list[Offer]) -> tuple[int, int, int, int]:
    """Grow "example" -> "instance" to the phrase it belongs to, "for example"."""
    i1, i2, j1, j2 = block
    for offer in offers:
        if offer.start <= i1 and i2 <= offer.end and (offer.start, offer.end) != (i1, i2):
            head, tail = source[offer.start:i1], source[i2:offer.end]
            if output[max(0, j1 - len(head)):j1] == head and output[j2:j2 + len(tail)] == tail:
                return offer.start, offer.end, j1 - len(head), j2 + len(tail)
    return block


def _offer_at(offers: dict[int, Offer], start: int, end: int) -> tuple[str, ...]:
    offer = offers.get(start)
    return offer.everything if offer is not None and offer.end == end else ()


def build_tokens(source: str, output: str, frozen: list[str] | None = None) -> tuple[list[dict], int]:
    """Split ``output`` into plain, changed and swappable runs.

    Returns the tokens and the number of source words that were changed.
    """
    blocks = _changes(source, output)
    if blocks is None:
        blocks = []
    source_offers = find_offers(source)
    before = {offer.start: offer for offer in source_offers}
    after = find_offers(output)
    blocks = [_widen(source, output, block, source_offers) for block in blocks]
    after_by_start = {offer.start: offer for offer in after}
    fixed = {term.lower() for term in frozen or []}
    marks: list[dict] = []
    changed_words = 0
    for i1, i2, j1, j2 in blocks:
        original, text = source[i1:i2], output[j1:j2]
        if not (_LETTER.search(original) or _LETTER.search(text)):
            continue
        choices = [original, *_offer_at(before, i1, i2), *_offer_at(after_by_start, j1, j2)]
        alternatives = list(dict.fromkeys(item for item in choices if item.lower() != text.lower()))
        changed_words += max(1, min(_words(original), _words(text)))
        kind = "synonym" if _words(original) == 1 and _words(text) == 1 else "phrase"
        if _words(original) > 8 or _words(text) > 8:
            kind = "structure"
        marks.append({"start": j1, "end": j2, "text": text, "original": original, "changed": True,
                      "changeType": kind, "alternatives": alternatives})
    taken = [(mark["start"], mark["end"]) for mark in marks]
    for offer in after:
        text = output[offer.start:offer.end]
        if any(offer.start < end and start < offer.end for start, end in taken):
            continue
        if fixed & set(re.findall(r"[\w'’-]+", text.lower())) or text.lower() in fixed:
            continue
        marks.append({"start": offer.start, "end": offer.end, "text": text, "original": text, "changed": False,
                      "alternatives": list(offer.everything)})
    marks.sort(key=lambda mark: mark["start"])
    tokens: list[dict] = []
    cursor = 0
    for mark in marks:
        if mark["start"] < cursor:
            continue
        if mark["start"] > cursor:
            tokens.append({"text": output[cursor:mark["start"]], "changed": False})
        cursor = mark["end"]
        tokens.append({key: value for key, value in mark.items() if key not in {"start", "end"}})
    if cursor < len(output):
        tokens.append({"text": output[cursor:], "changed": False})
    for index, token in enumerate(tokens):
        token["id"] = f"tok-{index}"
    return tokens, changed_words


def _settings(request: InteractiveParaphraseRequest, mode: str) -> InteractiveParaphraseRequest:
    """Turn a Paraphraser button and strength into the engine's settings."""
    if mode not in MODES:
        raise ValueError(f"paraphrase_mode must be one of {', '.join(MODES)}")
    engine_mode, share = MODES[mode]
    level, multiplier = STRENGTH[request.strength]
    return request.model_copy(update={"mode": WritingMode(engine_mode), "rewrite_level": RewriteLevel(level),
                                      "paraphrase_rate": min(1.0, share * multiplier)})


def compare(request: InteractiveParaphraseRequest, modes: tuple[str, ...] = COMPARED) -> dict:
    """The same text in several modes, with the built-in engine and no history."""
    engine = get_engine()
    return {"comparisons": [
        {"mode": mode, "plainText": engine.process(request.text, _settings(request, mode).to_config()).text}
        for mode in modes
    ]}


def paraphrase(request: InteractiveParaphraseRequest) -> dict:
    result = write(_settings(request, request.paraphrase_mode))
    output = result["text"]
    warnings = list(result.get("warnings") or [])
    missing = [term for term in request.frozen_terms
               if term.lower() in request.text.lower() and term.lower() not in output.lower()]
    if missing:
        warnings.append(f"The model changed words you froze: {', '.join(missing)}. Rephrase, or use the built-in engine.")
    tokens, changed = build_tokens(request.text, output, request.frozen_terms)
    source_words = _words(request.text)
    swappable = sum(1 for token in tokens if token.get("alternatives") and not token["changed"])
    if output.strip() == request.text.strip():
        warnings.append("No safe change was found for this text at this strength."
                        + (" Click an underlined word to swap it yourself, or raise the strength." if swappable else ""))
    return {
        "tokens": tokens,
        "plainText": output,
        "stats": {
            "originalWords": source_words,
            "paraphrasedWords": _words(output),
            "changedCount": sum(1 for token in tokens if token["changed"]),
            "changePercentage": min(100, round(100 * changed / source_words)) if source_words else 0,
            "sentences": len([part for part in re.split(r"[.!?]+(?:\s|$)", output) if part.strip()]),
            "characters": len(output),
        },
        "mode": request.paraphrase_mode,
        "engine": result.get("engine"),
        "warnings": warnings,
    }
