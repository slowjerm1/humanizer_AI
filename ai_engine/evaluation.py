"""Writing-mode evaluation harness.

Compares modes on writing-quality metrics and preservation checks. It does
not use detector scores as an objective: Human-Written mode is evaluated on
naturalness, clarity and meaning preservation, not on evading detection.
"""

from __future__ import annotations

import math
from collections import Counter

from ai_engine import resources
from ai_engine.config import WritingConfig, WritingMode
from ai_engine.quality import quality_check
from ai_engine.textutils import count_syllables, sentence_spans, words

AI_PHRASES = [phrase.lower() for phrase in resources.ai_phrases()]


def text_metrics(text: str) -> dict[str, float]:
    tokens = words(text)
    lower = [token.lower() for token in tokens]
    sentences = [span.text for span in sentence_spans(text)]
    lengths = [len(words(sentence)) for sentence in sentences]
    word_count = len(tokens)
    sentence_count = len(sentences)
    avg_length = word_count / sentence_count if sentence_count else 0.0
    variance = (
        sum((length - avg_length) ** 2 for length in lengths) / sentence_count
        if sentence_count
        else 0.0
    )
    syllables = sum(count_syllables(token) for token in tokens)
    flesch = (
        206.835 - 1.015 * (word_count / sentence_count) - 84.6 * (syllables / word_count)
        if word_count and sentence_count
        else 0.0
    )
    counts = Counter(lower)
    ngrams = [tuple(lower[i:i + 3]) for i in range(max(0, len(lower) - 2))]
    repeated = 0
    if ngrams:
        ngram_counts = Counter(ngrams)
        repeated = sum(count - 1 for count in ngram_counts.values() if count > 1)
    return {
        "word_count": float(word_count),
        "sentence_count": float(sentence_count),
        "avg_sentence_length": round(avg_length, 2),
        "sentence_length_std": round(math.sqrt(variance), 2),
        "type_token_ratio": round(len(counts) / word_count, 4) if word_count else 0.0,
        "flesch_reading_ease": round(flesch, 2),
        "trigram_repetition": round(repeated / len(ngrams), 4) if ngrams else 0.0,
        "ai_phrase_density": round(
            sum(text.lower().count(phrase) for phrase in AI_PHRASES) * 100 / word_count, 3
        )
        if word_count
        else 0.0,
        "contraction_ratio": round(
            sum(1 for token in tokens if "'" in token or "’" in token) / word_count, 4
        )
        if word_count
        else 0.0,
    }


def _delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    return {
        key: round(after.get(key, 0.0) - before.get(key, 0.0), 4)
        for key in before
        if isinstance(before[key], (int, float))
    }


def evaluate_modes(
    engine,
    text: str,
    modes: list[WritingMode] | None = None,
    base_config: WritingConfig | None = None,
) -> dict:
    """Run several modes over the same text and compare quality metrics."""
    selected = modes or [
        WritingMode.HUMAN_WRITTEN,
        WritingMode.ACADEMIC,
        WritingMode.SIMPLE,
        WritingMode.FLOWING,
        WritingMode.PARAPHRASE,
    ]
    base = base_config or WritingConfig()
    original_metrics = text_metrics(text)
    results = []
    for mode in selected:
        config = WritingConfig.from_dict({**base.to_dict(), "mode": mode.value})
        result = engine.process(text, config)
        metrics = text_metrics(result.text)
        quality = quality_check(text, result.text)
        results.append(
            {
                "mode": mode.value,
                "text": result.text,
                "metrics": metrics,
                "delta": _delta(original_metrics, metrics),
                "quality": quality["summary"],
                "changes": len(result.changes),
                "warnings": result.warnings,
            }
        )
    return {
        "original_metrics": original_metrics,
        "modes": results,
        "note": (
            "Evaluation uses writing-quality and preservation metrics. Detector "
            "scores are intentionally excluded as an optimisation target."
        ),
    }