"""Quality-assurance checks for transformed text.

Automated checks raise warnings for human review. A changed number or
citation is flagged, never silently treated as an error.
"""

from __future__ import annotations

import re
from collections import Counter

from ai_engine.textutils import count_syllables, sentence_spans, words

CITATION_RE = re.compile(
    r"\([A-Z][^()]*\d{4}[a-z]?\)|\[(?:\d+[,\-\s]*)+\]|\\cite\{[^}]+\}"
)
NUMBER_RE = re.compile(r"(?<![\w])[-+]?\d+(?:[.,]\d+)*%?(?![\w])")
ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")
PROPER_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
# True when the text immediately before a token ended a sentence (or started
# the document), allowing for intervening quotes or brackets.
_SENTENCE_TAIL_RE = re.compile(r"(?:\A|[.!?:;]\s+|\n\s*)[\"'(]*\s*\Z")
HEADING_RE = re.compile(r"^\s*#{1,6}\s+|^\s*\d+(?:\.\d+)*\s+[A-Z]", re.MULTILINE)
LIST_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)


def _flesch(text: str) -> float:
    tokens = words(text)
    sentences = max(1, len(sentence_spans(text)))
    if not tokens:
        return 0.0
    syllables = sum(count_syllables(token) for token in tokens)
    return 206.835 - 1.015 * (len(tokens) / sentences) - 84.6 * (syllables / len(tokens))


def _ngram_repetition(tokens: list[str], n: int = 3) -> float:
    if len(tokens) < n + 1:
        return 0.0
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(ngrams)


def _named_entities(text: str) -> set[str]:
    """Capitalised tokens that plausibly name something.

    A single capitalised word that opens a sentence is a typographic artefact
    ("Moreover", "It", "Three"), not evidence of a name, so it is ignored.
    Multi-word capitalised sequences ("New York") are kept wherever they appear,
    since they are almost always genuine names.
    """
    entities: set[str] = set()
    for match in PROPER_RE.finditer(text):
        token = match.group()
        if " " in token or not _SENTENCE_TAIL_RE.search(text[: match.start()]):
            entities.add(token)
    return entities


def _check(name: str, passed: bool, message: str, evidence: list[str] | None = None, severity: str = "warning") -> dict:
    return {
        "check": name,
        "status": "pass" if passed else "warn",
        "severity": "info" if passed else severity,
        "message": message,
        "evidence": evidence or [],
    }


def quality_check(original: str, revised: str) -> dict:
    checks: list[dict] = []

    original_citations = CITATION_RE.findall(original)
    revised_citations = CITATION_RE.findall(revised)
    missing_citations = sorted(set(original_citations) - set(revised_citations))
    added_citations = sorted(set(revised_citations) - set(original_citations))
    checks.append(
        _check(
            "citation_preservation",
            not missing_citations and not added_citations,
            "Citation markers are preserved." if not missing_citations else "Some citations may be missing or altered.",
            missing_citations + [f"added: {item}" for item in added_citations],
            severity="error",
        )
    )

    original_numbers = NUMBER_RE.findall(original)
    revised_numbers = NUMBER_RE.findall(revised)
    missing_numbers = list((Counter(original_numbers) - Counter(revised_numbers)).elements())
    added_numbers = list((Counter(revised_numbers) - Counter(original_numbers)).elements())
    checks.append(
        _check(
            "numerical_consistency",
            not missing_numbers and not added_numbers,
            "Numbers, percentages and dates are consistent."
            if not missing_numbers and not added_numbers
            else "Numbers, percentages or dates differ; review before accepting.",
            [f"missing: {item}" for item in missing_numbers]
            + [f"added: {item}" for item in added_numbers],
            severity="error",
        )
    )

    original_entities = _named_entities(original)
    revised_entities = _named_entities(revised)
    missing_entities = sorted(original_entities - revised_entities)
    checks.append(
        _check(
            "named_entity_consistency",
            not missing_entities,
            "Named entities are retained." if not missing_entities else "Some names may have changed or disappeared.",
            missing_entities[:20],
        )
    )

    original_terms = set(ACRONYM_RE.findall(original))
    revised_terms = set(ACRONYM_RE.findall(revised))
    missing_terms = sorted(original_terms - revised_terms)
    checks.append(
        _check(
            "terminology_consistency",
            not missing_terms,
            "Technical acronyms are preserved." if not missing_terms else "Technical acronyms may be missing.",
            missing_terms[:20],
        )
    )

    original_headings = len(HEADING_RE.findall(original))
    revised_headings = len(HEADING_RE.findall(revised))
    original_lists = len(LIST_RE.findall(original))
    revised_lists = len(LIST_RE.findall(revised))
    structure_ok = original_headings == revised_headings and original_lists == revised_lists
    checks.append(
        _check(
            "structural_consistency",
            structure_ok,
            "Headings and list structure are preserved."
            if structure_ok
            else "Heading or list counts differ between versions.",
            [
                f"headings: {original_headings} -> {revised_headings}",
                f"list items: {original_lists} -> {revised_lists}",
            ],
        )
    )

    original_words = words(original)
    revised_words = words(revised)
    ratio = len(revised_words) / len(original_words) if original_words else 1.0
    complete = 0.45 <= ratio <= 2.2
    checks.append(
        _check(
            "output_completeness",
            complete,
            f"Output length is {ratio:.0%} of the input.",
            [f"words: {len(original_words)} -> {len(revised_words)}"],
            severity="error" if ratio < 0.3 else "warning",
        )
    )

    readability_before = _flesch(original)
    readability_after = _flesch(revised)
    checks.append(
        _check(
            "readability",
            True,
            f"Flesch reading ease: {readability_before:.1f} -> {readability_after:.1f}.",
            [],
        )
    )

    repetition_before = _ngram_repetition([token.lower() for token in original_words])
    repetition_after = _ngram_repetition([token.lower() for token in revised_words])
    repetition_ok = repetition_after <= repetition_before + 0.05
    checks.append(
        _check(
            "repetition",
            repetition_ok,
            f"3-gram repetition: {repetition_before:.1%} -> {repetition_after:.1%}.",
            [],
        )
    )

    grammar_issues = []
    if re.search(r"\b(\w+)\s+\1\b", revised, re.IGNORECASE):
        grammar_issues.append("Repeated word detected.")
    if re.search(r"[ \t]{2,}", revised):
        grammar_issues.append("Multiple consecutive spaces detected.")
    if re.search(r"[.!?]\s+[a-z]", revised):
        grammar_issues.append("A sentence may start with a lowercase letter.")
    if revised.count("(") != revised.count(")") or revised.count("[") != revised.count("]"):
        grammar_issues.append("Unbalanced brackets detected.")
    checks.append(
        _check(
            "grammar",
            not grammar_issues,
            "No basic grammar issues detected." if not grammar_issues else "Basic grammar checks need review.",
            grammar_issues,
        )
    )

    warnings = [check for check in checks if check["status"] == "warn"]
    errors = [check for check in warnings if check["severity"] == "error"]
    return {
        "checks": checks,
        "summary": {
            "total": len(checks),
            "warnings": len(warnings),
            "errors": len(errors),
            "status": "fail" if errors else "review" if warnings else "pass",
        },
        "readability": {
            "before": round(readability_before, 2),
            "after": round(readability_after, 2),
        },
        "repetition": {
            "before": round(repetition_before, 4),
            "after": round(repetition_after, 4),
        },
    }