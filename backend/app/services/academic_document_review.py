"""Academic document scanning and preservation checks.

This service provides deterministic, explainable checks. It does not infer authorship
or claim to verify the truth of a cited source.
"""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

from document_processing.segmentation import segment_document

CITATION_PATTERNS = (
    re.compile(r"\([^()]{0,100}\b(?:19|20)\d{2}[a-z]?\b[^()]{0,80}\)"),
    re.compile(r"\[[0-9]{1,3}(?:\s*[,–-]\s*[0-9]{1,3})*\]"),
    re.compile(r"\bdoi\s*:\s*10\.\d{4,9}/[^\s]+", re.I),
    re.compile(r"https?://\S+", re.I),
)
NUMBER_RE = re.compile(r"(?<!\w)(?:£|\$|€)?\d+(?:[,.]\d+)*(?:%|\s?(?:kg|mg|km|cm|mm|years?|months?))?(?!\w)", re.I)
ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,9}\b")
QUOTE_RE = re.compile(r"“[^”]+”|‘[^’]+’|\"[^\"]+\"|'[^']{3,}'")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
GENERIC_PHRASES = (
    "plays a crucial role", "it is important to note", "in today's rapidly evolving",
    "offers valuable insights", "comprehensive understanding", "robust framework",
    "in conclusion", "taken together", "a wide range of", "delve into",
)
CLAIM_CUES = ("shows", "demonstrates", "indicates", "suggests", "found", "reveals",
              "according to", "the results", "the findings", "evidence")
INTERPRETATION_CUES = ("because", "therefore", "this suggests", "this means",
                       "which indicates", "may explain", "in contrast", "implies")


def _matches(patterns: tuple[re.Pattern, ...], text: str) -> list[str]:
    found: list[str] = []
    for pattern in patterns:
        found.extend(m.group(0) for m in pattern.finditer(text))
    return found


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def scan_academic_document(text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("Provide a document or text to scan.")
    words = WORD_RE.findall(text)
    sentences = _sentences(text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sections = segment_document(text)
    citations = _matches(CITATION_PATTERNS, text)
    numbers = NUMBER_RE.findall(text)
    acronyms = sorted(set(ACRONYM_RE.findall(text)))
    quotations = _matches((QUOTE_RE,), text)
    findings: list[dict] = []

    def add(code: str, title: str, severity: str, message: str, evidence: list[str] | None = None):
        findings.append({
            "id": f"{code}-{len(findings)+1}", "code": code, "title": title,
            "severity": severity, "message": message, "evidence": (evidence or [])[:5],
            "action": "Review the highlighted passage; accept a change only if it preserves your intended meaning.",
        })

    long_sentences = [s for s in sentences if len(WORD_RE.findall(s)) > 32]
    if long_sentences:
        add("sentence_length", "Long or dense sentences", "review",
            f"{len(long_sentences)} sentence(s) contain more than 32 words. This is a readability prompt, not a strict academic rule.",
            long_sentences)
    repeated = [(phrase, count) for phrase, count in Counter(s.lower() for s in sentences).items() if count > 1]
    if repeated:
        add("repetition", "Repeated sentences", "high",
            "Identical sentences appear more than once.", [f"{p} ({n} times)" for p, n in repeated])
    lower = text.lower()
    phrase_hits = [p for p in GENERIC_PHRASES if p in lower]
    if phrase_hits:
        add("formulaic_language", "Potentially formulaic expressions", "review",
            "These expressions are not inherently wrong; check whether they communicate a specific point.", phrase_hits)
    claim_sentences = [s for s in sentences if any(cue in s.lower() for cue in CLAIM_CUES)]
    unsupported_cues = [s for s in claim_sentences if not any(p in s for p in citations) and not re.search(r"\b(?:19|20)\d{2}\b", s)]
    if unsupported_cues:
        add("claim_citation_review", "Claims to check against evidence", "review",
            "Some evidence-oriented statements have no nearby detectable author–date or numbered citation. Check whether a citation is required; this is not proof that a claim is unsupported.",
            unsupported_cues)
    interpretation_gaps = [s for s in claim_sentences if not any(cue in s.lower() for cue in INTERPRETATION_CUES)]
    if interpretation_gaps:
        add("interpretation_review", "Findings that may need interpretation", "info",
            "Consider explaining why the reported result matters to your research question. Do not add interpretation unless it is supported by your analysis.",
            interpretation_gaps)
    if not citations:
        add("citation_presence", "No recognisable in-text citations detected", "review",
            "If this assignment uses external sources, check that citations are present and formatted consistently.")
    if not findings:
        add("no_major_flags", "No priority writing flags", "info",
            "The deterministic scan found no issues in its current review rules. This is not a guarantee that the document is error-free.")

    section_rows = [{
        "index": s.index, "heading": s.heading or f"Section {s.index + 1}",
        "word_count": len(WORD_RE.findall(s.text)),
        "paragraph_count": len([p for p in s.text.split("\n\n") if p.strip()]),
    } for s in sections]
    metrics = {
        "word_count": len(words), "sentence_count": len(sentences),
        "paragraph_count": len(paragraphs), "section_count": len(section_rows),
        "average_sentence_words": round(sum(len(WORD_RE.findall(s)) for s in sentences) / max(len(sentences), 1), 2),
        "long_sentence_count": len(long_sentences), "citation_count": len(citations),
        "quotation_count": len(quotations), "numeric_value_count": len(numbers),
        "acronym_count": len(acronyms),
    }
    return {
        "scan_type": "academic_document_quality",
        "notice": "Writing-quality and evidence-review assistance only. This scan does not determine authorship, verify source authenticity, or replace researcher judgement.",
        "metrics": metrics, "sections": section_rows, "findings": findings,
        "protected_content": {
            "citations": citations, "numbers_and_units": numbers,
            "acronyms": acronyms, "quotations": quotations,
        },
        "preservation_policy": [
            "Keep citations, quotations, figures, dates, units and named technical terms unchanged unless the researcher explicitly edits them.",
            "Do not add sources, findings, causal explanations or personal experience.",
            "Show every substantive revision for researcher approval.",
        ],
    }


def compare_preservation(original: str, revised: str) -> dict:
    if not original.strip() or not revised.strip():
        raise ValueError("Both original and revised text are required.")
    checks = []
    for label, pattern in (
        ("citations", CITATION_PATTERNS), ("numbers_and_units", (NUMBER_RE,)),
        ("quotations", (QUOTE_RE,)), ("acronyms", (ACRONYM_RE,)),
    ):
        before = _matches(pattern, original)
        after = _matches(pattern, revised)
        missing = [item for item in before if item not in after]
        added = [item for item in after if item not in before]
        checks.append({"category": label, "original_count": len(before),
                       "revised_count": len(after), "missing": missing[:20],
                       "added": added[:20], "status": "review" if missing or added else "passed"})
    ratio = SequenceMatcher(None, original, revised, autojunk=False).ratio()
    return {
        "similarity_ratio": round(ratio, 3),
        "checks": checks,
        "all_protected_content_retained": all(c["status"] == "passed" for c in checks),
        "notice": "This compares detectable protected spans and textual similarity. It cannot prove semantic equivalence; review argument, qualifications and conclusions manually.",
    }
