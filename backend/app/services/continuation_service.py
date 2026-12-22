"""Continue-writing scaffolds.

This project has no generative LLM by design, so "continue writing" cannot invent
the next paragraph. What it can do honestly is look at the last sentence and hand
back a small set of structurally specific prompts plus the evidence the draft is
missing, so the writer produces the next sentence themselves.
"""

from __future__ import annotations

import hashlib
import re

from ai_engine.textutils import words

# Each opener is grammatical with an ellipsis, so the writer supplies the content.
# Only the comparison opener takes the draft's own topic word, where a noun slot
# is guaranteed to read correctly.
OPENERS = {
    "example": "A concrete example is …",
    "evidence": "The strongest evidence for this comes from …",
    "mechanism": "The mechanism is straightforward: …",
    "counter": "The obvious objection is …",
    "consequence": "In practice this means …",
    "limit": "This breaks down when …",
    "comparison": "Compared with {keyword}, …",
    "question": "The open question is whether …",
}

# Adverbs and participles make poor topic labels ("Compared with surprising").
NOT_A_TOPIC = re.compile(r"(?:ly|ing|ed|est)$", re.IGNORECASE)

SUGGESTIONS = {
    "example": "A concrete example is …",
    "evidence": "The strongest evidence for this comes from …",
    "counter": "The obvious objection is …",
    "consequence": "In practice this means …",
}

EVIDENCE_HINTS = (
    ("number", re.compile(r"\b\d+(?:[.,]\d+)?%?\b")),
    ("named_source", re.compile(r"\b(?:according to|et al\.|\(\d{4}\)|[A-Z][a-z]+, \d{4})\b")),
    ("example", re.compile(r"\b(?:for example|for instance|such as|e\.g\.)\b", re.IGNORECASE)),
)


def _pick(candidates: list[str], key: str, count: int) -> list[str]:
    """Deterministic, seed-stable choice so the same draft gets the same prompts."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    ordered = sorted(candidates, key=lambda item: hashlib.sha256((item + key).encode()).digest())
    offset = digest[0] % max(1, len(ordered))
    return [ordered[(offset + i) % len(ordered)] for i in range(min(count, len(ordered)))]


def continue_writing(text: str, context: str | None = None) -> dict:
    stripped = text.strip()
    if not stripped:
        return {
            "openers": [],
            "opener": "",
            "gaps": [],
            "note": "Nothing to continue from yet.",
        }
    draft = context or text
    last = re.split(r"(?<=[.!?])\s+", stripped)[-1]

    gaps = [name for name, pattern in EVIDENCE_HINTS if not pattern.search(draft)]
    keyword = next(
        (
            word.lower()
            for word in reversed(words(last))
            if len(word) > 5 and word.isalpha() and not NOT_A_TOPIC.search(word)
        ),
        "this",
    )
    chosen = _pick(
        [template.format(keyword=keyword) for template in OPENERS.values()],
        last,
        3,
    )
    suggestions = [
        {"kind": kind, "text": template.format(keyword=keyword)}
        for kind, template in SUGGESTIONS.items()
    ]
    return {
        "openers": chosen,
        "opener": chosen[0],
        "suggestions": suggestions,
        "gaps": gaps,
        "keyword": keyword,
        "note": (
            "No generative model runs locally, so this inserts a scaffold rather than finished "
            "prose. Write the substance yourself; that is also what keeps the draft honest."
        ),
        "evidence_note": (
            "Missing from the draft: " + ", ".join(gaps) + "."
            if gaps
            else "The draft already carries a number, a named source and an example."
        ),
    }
