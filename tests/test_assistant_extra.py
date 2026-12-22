"""Regression tests for the continuation scaffold and originality excerpts."""

from __future__ import annotations

from backend.app.services.continuation_service import continue_writing
from backend.app.services.plagiarism_service import compare_with_sources

SENTENCE = "The results were surprising for the whole team."


def test_continuation_returns_grammatical_openers():
    result = continue_writing(SENTENCE)
    assert result["openers"]
    for opener in result["openers"]:
        assert "…" in opener
        # Adverbs and participles must not be pressed into a noun slot.
        assert "surprising" not in opener


def test_continuation_is_deterministic():
    assert continue_writing(SENTENCE)["openers"] == continue_writing(SENTENCE)["openers"]


def test_continuation_does_not_ship_empty_openers():
    assert continue_writing("   ")["openers"] == []


def test_continuation_reports_evidence_gaps():
    gaps = continue_writing(SENTENCE)["gaps"]
    assert "number" in gaps and "named_source" in gaps
    with_evidence = continue_writing("According to Smith, 2020, for example, 47% of cases improved.")
    assert with_evidence["gaps"] == []


def test_continuation_endpoint(client):
    body = client.post("/api/v1/continue", json={"text": SENTENCE}).json()
    assert body["openers"]
    assert body["note"].startswith("No generative model")


def test_plagiarism_excerpt_keeps_original_casing():
    text = (
        "It refers to Long-Term changes in temperature, rainfall and wind patterns "
        "across the whole region during the last decade."
    )
    source = text
    result = compare_with_sources(text, [{"name": "s", "text": source}])
    match = result["matches"][0]
    # The UI shows excerpt_text (original punctuation); excerpt is the plain
    # token join used for matching and for the report export.
    assert match["excerpt"].startswith("it refers to long-term changes")
    assert match["excerpt_text"].startswith("It refers to Long-Term changes")
    assert "Long-Term" in match["excerpt_text"]
