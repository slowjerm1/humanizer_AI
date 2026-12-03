"""Reproducible, local comparison metrics for writing-tool outputs.

These metrics describe observable text properties and exact preservation. They
are not semantic-equivalence scores and do not establish that one product is
better. Human review remains necessary for meaning, grammar and factual quality.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Callable

from ai_engine.evaluation import text_metrics
from ai_engine.quality import quality_check

PROTECTED_PATTERNS = {
    "citations": re.compile(
        r"\([^()]*\b\d{4}[a-z]?\b[^()]*\)|\[(?:\d+[,\-\s]*)+\]|\\cite\{[^}]+\}"
    ),
    "numbers": re.compile(r"(?<![\w])[-+]?\d+(?:[.,]\d+)*%?(?![\w])"),
    "acronyms": re.compile(r"\b[A-Z][A-Z0-9]{1,}\b"),
    "urls": re.compile(r"\bhttps?://[^\s)]+", re.IGNORECASE),
    "emails": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
}


def protected_span_report(source: str, output: str) -> dict:
    """Report exact multiset retention for selected high-risk spans."""
    groups = {}
    total_source = total_retained = 0
    for name, pattern in PROTECTED_PATTERNS.items():
        expected = Counter(pattern.findall(source))
        actual = Counter(pattern.findall(output))
        expected_count = sum(expected.values())
        retained = sum((expected & actual).values())
        groups[name] = {
            "source_count": expected_count,
            "retained_count": retained,
            "recall": round(retained / expected_count, 4) if expected_count else None,
            "missing": list((expected - actual).elements()),
        }
        total_source += expected_count
        total_retained += retained
    return {
        "source_count": total_source,
        "retained_count": total_retained,
        "exact_recall": round(total_retained / total_source, 4) if total_source else 1.0,
        "groups": groups,
    }


def compare_output(
    source: str,
    output: str,
    tool: str,
    case_id: str,
    elapsed_ms: float | None = None,
) -> dict:
    """Create descriptive metrics without claiming semantic equivalence."""
    source_words = source.split()
    output_words = output.split()
    source_tokens = [x.lower() for x in re.findall(r"\b[\w'-]+\b", source)]
    output_tokens = [x.lower() for x in re.findall(r"\b[\w'-]+\b", output)]
    source_counts, output_counts = Counter(source_tokens), Counter(output_tokens)
    shared = sum((source_counts & output_counts).values())
    lexical_recall = shared / len(source_tokens) if source_tokens else 1.0
    lexical_precision = (
        shared / len(output_tokens) if output_tokens else (1.0 if not source_tokens else 0.0)
    )
    preservation = protected_span_report(source, output)
    quality = quality_check(source, output)
    return {
        "case_id": case_id,
        "tool": tool,
        "source_word_count": len(source_words),
        "output_word_count": len(output_words),
        "word_count_ratio": round(len(output_words) / len(source_words), 4) if source_words else 1.0,
        "source_metrics": text_metrics(source),
        "output_metrics": text_metrics(output),
        "lexical_overlap": {
            "multiset_precision": round(lexical_precision, 4),
            "multiset_recall": round(lexical_recall, 4),
        },
        "protected_spans": preservation,
        "quality_checks": quality["summary"],
        "readability_delta": quality["readability"]["after"] - quality["readability"]["before"],
        "elapsed_ms": round(elapsed_ms, 3) if elapsed_ms is not None else None,
        "characters_per_second": (
            round(len(source) / (elapsed_ms / 1000), 2)
            if elapsed_ms is not None and elapsed_ms > 0
            else None
        ),
        "human_review": {
            "meaning_preservation_1_to_5": None,
            "grammar_1_to_5": None,
            "clarity_1_to_5": None,
            "academic_or_contextual_fit_1_to_5": None,
            "factual_accuracy_1_to_5": None,
            "reviewer_notes": "",
        },
        "interpretation_note": (
            "Lexical overlap is not semantic similarity. Automated checks cannot "
            "confirm that the argument, nuance or factual meaning is preserved."
        ),
    }


def time_call(call: Callable[[], str]) -> tuple[str, float]:
    started = time.perf_counter()
    result = call()
    return result, (time.perf_counter() - started) * 1000
