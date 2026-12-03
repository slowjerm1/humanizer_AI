"""Sentence-level writing-pattern review for transparent editorial feedback.

Flags generic or repetitive language; it does not classify authorship or estimate
third-party detector scores.
"""
from __future__ import annotations

import re

from backend.app.services.style_diagnostics import PHRASES, TRANSITIONS

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+|$)", re.S)


def scan_writing_patterns(text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("Provide text to review.")
    sentences = []
    for match in SENTENCE_RE.finditer(text):
        value = match.group(0)
        leading = len(value) - len(value.lstrip())
        sentence = value.strip()
        if not sentence:
            continue
        start = match.start() + leading
        end = start + len(sentence)
        lower = sentence.lower()
        reasons = []
        spans = []
        for phrase in PHRASES:
            for hit in re.finditer(re.escape(phrase), sentence, re.I):
                reasons.append("Common academic formula")
                spans.append({"start": start + hit.start(), "end": start + hit.end(),
                              "text": hit.group(0), "reason": "Common academic formula"})
        for transition in TRANSITIONS:
            for hit in re.finditer(r"\b" + re.escape(transition) + r"\b", sentence, re.I):
                if transition.lower() in {"furthermore", "moreover", "additionally", "consequently"}:
                    reasons.append("Transition-heavy phrasing")
                    spans.append({"start": start + hit.start(), "end": start + hit.end(),
                                  "text": hit.group(0), "reason": "Transition-heavy phrasing"})
        words = WORD_RE.findall(sentence)
        if len(words) > 32:
            reasons.append("Long or clause-dense sentence")
        if re.search(r"\b(?:various|numerous|significant|important|crucial|robust|comprehensive)\b", lower):
            reasons.append("Potentially broad or unspecific wording")
        unique_reasons = list(dict.fromkeys(reasons))
        if unique_reasons:
            sentences.append({
                "id": f"sentence-{len(sentences)+1}", "start": start, "end": end,
                "text": sentence, "word_count": len(words),
                "reasons": unique_reasons, "phrase_spans": spans,
                "severity": "review" if len(unique_reasons) < 2 else "high",
                "action": "Check whether this wording expresses your specific evidence and intended point. Rewrite only if it improves accuracy and clarity.",
            })
    return {
        "items": sentences,
        "flagged_count": len(sentences),
        "notice": "These are editorial review cues for generic, repetitive or dense wording. They are not AI-authorship findings and do not predict external detector results.",
    }
