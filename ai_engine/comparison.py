"""Comparison engine for original and revised text."""

from __future__ import annotations

import difflib
import html
import math
from collections import Counter

from ai_engine.textutils import content_words, sentence_spans, words


def _cosine(left: Counter, right: Counter) -> float:
    if not left or not right:
        return 0.0
    common = set(left) & set(right)
    numerator = sum(left[token] * right[token] for token in common)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def text_similarity(original: str, revised: str) -> dict[str, float]:
    original_words = [word.lower() for word in words(original)]
    revised_words = [word.lower() for word in words(revised)]
    original_content = Counter(word.lower() for word in content_words(original))
    revised_content = Counter(word.lower() for word in content_words(revised))
    set_left, set_right = set(original_content), set(revised_content)
    union = set_left | set_right
    jaccard = len(set_left & set_right) / len(union) if union else 1.0
    return {
        "content_cosine": round(_cosine(original_content, revised_content), 4),
        "content_jaccard": round(jaccard, 4),
        "length_ratio": round(len(revised_words) / len(original_words), 4) if original_words else 1.0,
        "sentence_count_delta": len(sentence_spans(revised)) - len(sentence_spans(original)),
    }


def _word_diff(original: str, revised: str) -> list[dict]:
    left = original.split()
    right = revised.split()
    matcher = difflib.SequenceMatcher(a=left, b=right, autojunk=False)
    operations = []
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        operations.append(
            {
                "operation": tag,
                "original": " ".join(left[a1:a2]),
                "revised": " ".join(right[b1:b2]),
            }
        )
    return operations


def _sentence_diff(original: str, revised: str) -> list[dict]:
    left = [span.text for span in sentence_spans(original)]
    right = [span.text for span in sentence_spans(revised)]
    matcher = difflib.SequenceMatcher(a=left, b=right, autojunk=False)
    operations = []
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        operations.append(
            {
                "operation": tag,
                "original": left[a1:a2],
                "revised": right[b1:b2],
            }
        )
    return operations


def render_diff_html(original: str, revised: str) -> str:
    left = original.split()
    right = revised.split()
    matcher = difflib.SequenceMatcher(a=left, b=right, autojunk=False)
    pieces: list[str] = []
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag == "equal":
            pieces.append(html.escape(" ".join(left[a1:a2])))
        elif tag == "delete":
            pieces.append(f"<del>{html.escape(' '.join(left[a1:a2]))}</del>")
        elif tag == "insert":
            pieces.append(f"<ins>{html.escape(' '.join(right[b1:b2]))}</ins>")
        else:
            pieces.append(f"<del>{html.escape(' '.join(left[a1:a2]))}</del>")
            pieces.append(f"<ins>{html.escape(' '.join(right[b1:b2]))}</ins>")
    return " ".join(pieces)


def compare_texts(original: str, revised: str) -> dict:
    similarity = text_similarity(original, revised)
    operations = _word_diff(original, revised)
    additions = sum(1 for op in operations if op["operation"] == "insert")
    deletions = sum(1 for op in operations if op["operation"] == "delete")
    replacements = sum(1 for op in operations if op["operation"] == "replace")
    return {
        "similarity": similarity,
        "summary": {
            "additions": additions,
            "deletions": deletions,
            "replacements": replacements,
            "changed_segments": len(operations),
        },
        "word_diff": operations,
        "sentence_diff": _sentence_diff(original, revised),
        "diff_html": render_diff_html(original, revised),
    }