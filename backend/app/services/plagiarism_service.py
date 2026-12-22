"""Local originality check.

Scope is stated plainly: this compares a document against *local text you have
supplied* — your own corpus, a reference folder, or pasted sources. It is not an
internet-wide plagiarism database, and it never fetches pages. Competitors
advertise a web search; this implementation gives the same workflow offline and
is honest about the boundary.

Matching uses word 8-gram overlap with a containment ratio, which is robust to
small edits and reports a located span rather than a single score.
"""

from __future__ import annotations

import re
from pathlib import Path

from ai_engine.textutils import words

SHINGLE = 8
# Hyphens join a token: "long-term" is one word for matching, exactly as in the
# rewrite engine, so a shared phrase is not split into two shorter shingles.
_WORD_RE = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")
SUPPORTED_SUFFIXES = {".txt", ".md", ".doc", ".docx", ".pdf"}


def _normalised_tokens(text: str) -> list[str]:
    return [match.group().lower() for match in _WORD_RE.finditer(text)]


def _shingles(tokens: list[str], size: int = SHINGLE) -> set[tuple[str, ...]]:
    if len(tokens) < size:
        return set()
    return {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def _snippet(tokens: list[str], start: int, size: int = 24) -> str:
    return " ".join(tokens[start:start + size])


def _original_snippet(text: str, start: int, size: int) -> str:
    """Same excerpt with the author's own capitalisation and punctuation."""
    # Use the same tokenisation as the matcher so indexes line up, but keep the
    # author's own hyphenation and casing in the excerpt.
    tokens = [match.group() for match in _WORD_RE.finditer(text)]
    spans = [match.span() for match in _WORD_RE.finditer(text)]
    if not tokens:
        return ""
    last_end = spans[min(start + size, len(tokens)) - 1][1]
    return text[spans[start][0]:last_end]


def compare_with_sources(text: str, sources: list[dict]) -> dict:
    """Compare ``text`` against ``sources`` ([{name, text}]) and locate matches."""
    target_tokens = _normalised_tokens(text)
    target_shingles = _shingles(target_tokens)
    matches: list[dict] = []
    for source in sources:
        source_tokens = _normalised_tokens(source.get("text", ""))
        source_shingles = _shingles(source_tokens)
        if not source_shingles or not target_shingles:
            continue
        overlap = target_shingles & source_shingles
        if not overlap:
            continue
        # Locate the first contiguous run of overlapping shingles.
        span_start = None
        best_run = 0
        run = 0
        best_start = 0
        for index in range(len(target_tokens) - SHINGLE + 1):
            window = tuple(target_tokens[index:index + SHINGLE])
            if window in overlap:
                if span_start is None:
                    span_start = index
                run += 1
                if run > best_run:
                    best_run = run
                    best_start = span_start
            else:
                span_start = None
                run = 0
        matches.append(
            {
                "source": source.get("name", "source"),
                "similarity": round(100 * len(overlap) / len(target_shingles), 1),
                "containment_in_source": round(100 * len(overlap) / len(source_shingles), 1),
                "matched_words": best_run + SHINGLE - 1 if best_run else 0,
                "matched_length": best_run + SHINGLE - 1 if best_run else 0,
                "excerpt": _snippet(target_tokens, best_start) if best_run else "",
                "excerpt_text": (
                    _original_snippet(text, best_start, best_run + SHINGLE - 1) if best_run else ""
                ),
            }
        )
    matches.sort(key=lambda item: item["similarity"], reverse=True)
    overall = max((item["similarity"] for item in matches), default=0.0)
    longest = max((item["matched_words"] for item in matches), default=0)
    if overall >= 35 or longest >= 60:
        level = "high"
    elif overall >= 15 or longest >= 25:
        level = "moderate"
    elif overall > 0:
        level = "low"
    else:
        level = "none"
    return {
        "word_count": len(target_tokens),
        "sources_checked": len(sources),
        "overall_similarity": overall,
        "longest_match_words": longest,
        "level": level,
        "matches": matches[:20],
        "scope": (
            "Compares against the local sources you supplied only. It does not search "
            "the web and is not a substitute for a licensed plagiarism database."
        ),
    }


def load_source_folder(path: str | Path, limit_files: int = 50, limit_chars: int = 400_000) -> list[dict]:
    """Read local reference files as comparison sources."""
    directory = Path(path).expanduser()
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")
    sources: list[dict] = []
    for item in sorted(directory.rglob("*")):
        if len(sources) >= limit_files:
            break
        if not item.is_file() or item.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            if item.suffix.lower() in {".txt", ".md"}:
                content = item.read_text(encoding="utf-8", errors="replace")
            else:
                from document_processing.extractors import extract_document

                content = extract_document(item.read_bytes(), item.name).text
        except (OSError, ValueError):
            continue
        sources.append({"name": item.name, "text": content[:limit_chars]})
    return sources


def quoted_passages(text: str) -> dict:
    """Find quoted passages, which should be attributed rather than rewritten."""
    spans: list[dict] = []
    for match in re.finditer(r"[\"“]([^\"”]{8,400})[\"”]", text):
        inner = match.group(1).strip()
        spans.append({"quote": inner, "words": len(words(inner)), "start": match.start()})
    block = re.findall(r"(?m)^>\s?(.+)$", text)
    for line in block:
        spans.append({"quote": line.strip(), "words": len(words(line)), "start": -1})
    return {
        "count": len(spans),
        "quotes": spans[:25],
        "note": (
            "Quoted material is treated as attributed third-party text. Rewriting a quote "
            "changes what someone said, so quotes are preserved and excluded from rewriting."
        ),
    }
