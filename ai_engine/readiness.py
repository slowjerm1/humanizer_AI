"""Detector-readiness audit for a piece of text.

This is the "why does it still look AI?" panel that competing tools show. It is
deliberately separate from the detector: the detector estimates authorship, this
module explains *which measurable properties* drive the estimate and what a human
editor would change. Nothing here claims authorship or guarantees a score.
"""

from __future__ import annotations

from collections import Counter

from ai_engine.textutils import FUNCTION_WORDS, sentence_spans, word_spans
from detection_engine.features import AI_PHRASES, BE_VERBS, HEDGES, extract_features

BANNED_OPENERS = (
    "furthermore", "moreover", "additionally", "in addition", "consequently",
    "in conclusion", "overall", "firstly", "secondly", "lastly", "in summary",
    "it is important to note", "it is worth noting", "notably", "ultimately",
)

TEMPLATE_OPENERS = ("in today's", "in the realm of", "in the world of", "when it comes to")


def _pct(value: float) -> float:
    return round(value * 100, 1)


def opener_analysis(text: str) -> dict:
    """Find sentence openers that read like a template rather than a voice."""
    spans = sentence_spans(text)
    flagged = []
    counts: Counter[str] = Counter()
    for span in spans:
        first = span.text.split(maxsplit=1)[0].strip(",;:").lower() if span.text.split() else ""
        if not first:
            continue
        counts[first] += 1
        if first in BANNED_OPENERS or span.text.lower().lstrip().startswith(TEMPLATE_OPENERS):
            flagged.append({"text": span.text[:160], "opener": first})
    repeated = [
        {"opener": opener, "count": count}
        for opener, count in counts.most_common()
        if count > 1 and opener not in FUNCTION_WORDS
    ]
    return {
        "sentence_count": len(spans),
        "flagged": flagged[:20],
        "flagged_count": len(flagged),
        "repeated_openers": repeated[:10],
    }


def sentence_rhythm(text: str) -> dict:
    """Describe sentence-length rhythm, which is one of the strongest signals."""
    lengths = [len(span.text.split()) for span in sentence_spans(text)]
    if not lengths:
        return {"lengths": [], "variation": 0.0, "longest": 0, "shortest": 0, "uniform": True}
    mean = sum(lengths) / len(lengths)
    variance = sum((length - mean) ** 2 for length in lengths) / len(lengths)
    std = variance ** 0.5
    return {
        "mean": round(mean, 1),
        "std_dev": round(std, 1),
        "longest": max(lengths),
        "shortest": min(lengths),
        "uniform": std < 4.0 and len(lengths) >= 4,
        "very_long": sum(1 for length in lengths if length >= 41),
        "very_short": sum(1 for length in lengths if 3 <= length <= 8),
    }


def vocabulary_profile(text: str) -> dict:
    tokens = [span.text for span in word_spans(text)]
    if not tokens:
        return {"word_count": 0, "type_token_ratio": 0.0, "long_word_ratio": 0.0, "repeated": []}
    lowered = [token.lower() for token in tokens]
    content = [token for token in lowered if token not in FUNCTION_WORDS]
    content_counts = Counter(content)
    return {
        "word_count": len(tokens),
        "type_token_ratio": round(len(set(lowered)) / len(lowered), 3),
        "long_word_ratio": _pct(sum(1 for token in tokens if len(token) >= 7) / len(tokens)),
        "repeated": [
            {"word": word, "count": count}
            for word, count in content_counts.most_common(5)
            if count >= 3
        ],
    }


def phrase_analysis(text: str) -> dict:
    """Locate formulaic phrases so the editor can highlight them in place."""
    lowered = text.lower()
    found = []
    for phrase in AI_PHRASES:
        start = 0
        while True:
            index = lowered.find(phrase, start)
            if index == -1:
                break
            found.append({"phrase": phrase, "start": index, "end": index + len(phrase)})
            start = index + 1
    counts: dict[str, int] = {}
    for item in found:
        counts[item["phrase"]] = counts.get(item["phrase"], 0) + 1
    return {
        "count": len(found),
        "matches": sorted(found, key=lambda item: item["start"]),
        "phrases": sorted(
            ({"phrase": phrase, "count": count} for phrase, count in counts.items()),
            key=lambda item: (-item["count"], item["phrase"]),
        )[:10],
    }


def hedge_analysis(text: str) -> dict:
    lowered = [span.text.lower() for span in word_spans(text)]
    count = sum(1 for token in lowered if token in HEDGES)
    return {
        "count": count,
        "per_100_words": round(100 * count / len(lowered), 1) if lowered else 0.0,
        "examples": [token for token in lowered if token in HEDGES][:8],
    }


def passive_analysis(text: str) -> dict:
    lowered = [span.text.lower() for span in word_spans(text)]
    count = sum(
        1
        for index in range(len(lowered) - 1)
        if lowered[index] in BE_VERBS and lowered[index + 1].endswith(("ed", "en"))
    )
    return {
        "count": count,
        "per_100_words": round(100 * count / len(lowered), 1) if lowered else 0.0,
    }


def contractions(text: str) -> dict:
    total = len(word_spans(text))
    count = text.count("'") + text.count("’")
    return {
        "count": count,
        "per_100_words": round(100 * count / total, 1) if total else 0.0,
    }


def readiness_audit(text: str) -> dict:
    """Return ranked, actionable findings plus a non-authoritative checklist.

    The ``checks`` list is phrased as editing actions, not as a promise that a
    particular detector score will be reached. Detector scores are never part of
    this output on purpose: optimising against one detector is not humanisation.
    """
    features = extract_features(text)
    rhythm = sentence_rhythm(text)
    openers = opener_analysis(text)
    phrases = phrase_analysis(text)
    vocabulary = vocabulary_profile(text)
    hedges = hedge_analysis(text)
    passive = passive_analysis(text)
    contractions_info = contractions(text)

    findings: list[dict] = []

    def add(key: str, severity: str, title: str, detail: str, action: str) -> None:
        findings.append(
            {
                "key": key,
                "severity": severity,
                "title": title,
                "detail": detail,
                "action": action,
            }
        )

    severity = "high" if phrases["count"] >= 3 else "medium"
    if phrases["count"] >= 1:
        add(
            "formulaic_phrases",
            severity,
            f"{phrases['count']} formulaic phrases",
            "Phrases like 'it is important to note' or 'plays a crucial role' are the most common "
            "machine-writing tell.",
            "Replace them with plain wording, or delete them: most add no meaning.",
        )
    if openers["flagged_count"] >= 2 or openers["repeated_openers"]:
        add(
            "template_openers",
            "medium",
            "Template sentence openers",
            f"{openers['flagged_count']} sentences start with a stock transition.",
            "Vary how sentences begin; let some start with the subject or a specific detail.",
        )
    if rhythm["uniform"]:
        add(
            "uniform_rhythm",
            "high",
            f"Uniform sentence length (±{rhythm['std_dev']} words)",
            "Even rhythm across a paragraph is a strong statistical signal.",
            "Mix one short sentence into longer ones; split a 40+ word sentence.",
        )
    if rhythm["very_long"] >= 2:
        add(
            "very_long_sentences",
            "medium",
            f"{rhythm['very_long']} very long sentences",
            "Sentences over 40 words are common in generated text.",
            "Split them at a natural conjunction.",
        )
    if vocabulary["long_word_ratio"] >= 30:
        add(
            "elevated_vocabulary",
            "medium",
            f"{vocabulary['long_word_ratio']}% long words",
            "A uniformly elevated vocabulary reads as over-polished.",
            "Use a shorter synonym where it loses nothing.",
        )
    if hedges["per_100_words"] >= 2:
        add(
            "hedging",
            "medium",
            f"{hedges['per_100_words']} hedges per 100 words",
            "Stacked qualifiers ('may potentially') dilute the claim.",
            "Commit to the claim, or keep only one qualifier.",
        )
    if passive["per_100_words"] >= 8:
        add(
            "passive_voice",
            "low",
            f"{passive['per_100_words']} passive constructions per 100 words",
            "Heavy passive voice hides who does what.",
            "Name the actor where it matters.",
        )
    if features.word_count >= 120 and contractions_info["count"] == 0:
        add(
            "no_contractions",
            "low",
            "No contractions",
            "Long prose with no contractions reads stiff, though this is register-dependent.",
            "Use contractions only where the register allows (informal, blog, essay voice).",
        )
    if vocabulary["repeated"]:
        worst = vocabulary["repeated"][0]
        add(
            "repetition",
            "low",
            f"'{worst['word']}' used {worst['count']} times",
            "Repeated content words make text feel padded.",
            "Vary the wording or cut the repeats.",
        )

    severity_rank = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda item: severity_rank[item["severity"]])

    return {
        "word_count": features.word_count,
        "sentence_count": features.sentence_count,
        "findings": findings,
        "high_count": sum(1 for item in findings if item["severity"] == "high"),
        "rhythm": rhythm,
        "openers": openers,
        "phrases": phrases,
        "vocabulary": vocabulary,
        "hedges": hedges,
        "passive": passive,
        "contractions": contractions_info,
        "note": (
            "These are editing observations, not a verdict on authorship and not a target "
            "score. Detector outputs are estimates and differ between tools."
        ),
    }
