"""Optional quality/measurement extras: graceful degradation and surfacing.

GPT-2 perplexity, sentence-transformers similarity, LanguageTool grammar and
NLTK WordNet synonyms are all optional. The pipeline must keep working when they
are absent and report honestly when they are present, so these tests assert the
*shape* of the results rather than any particular availability.
"""

from __future__ import annotations

import pytest

from ai_engine import grammar, memory, similarity, synonyms
from ai_engine.config import WritingMode
from detection_engine import perplexity

TEXT = (
    "Climate change is one of the most pressing challenges facing the world today. "
    "It refers to long-term changes in temperature, rainfall and wind patterns."
)


@pytest.mark.skipif(perplexity.perplexity_available(), reason="transformers/torch installed")
def test_perplexity_reports_missing_extra():
    result = perplexity.compute_perplexity(TEXT)
    assert result["available"] is False
    assert result["perplexity"] is None
    assert "pip install" in result["note"]


@pytest.mark.skipif(similarity.similarity_available(), reason="sentence-transformers installed")
def test_similarity_reports_missing_extra():
    result = similarity.semantic_similarity(TEXT, TEXT)
    assert result["available"] is False
    assert result["score"] is None
    assert "pip install" in result["note"]


@pytest.mark.skipif(grammar.grammar_available(), reason="language-tool-python installed")
def test_grammar_falls_back_to_the_offline_proofreader():
    report = grammar.check_grammar("He recieved the the letter.")
    assert report["available"] is True
    assert report["engine"] == "offline"
    assert {"SPELLING", "REPEATED_WORD"} <= {issue["rule_id"] for issue in report["issues"]}
    assert "pip install" in report["note"]
    assert grammar.correct("He recieved the the letter.")["text"] == "He received the letter."


@pytest.mark.skipif(synonyms.wordnet_available(), reason="WordNet corpus installed")
def test_synonyms_empty_without_corpus():
    assert synonyms.synonym_candidates("significant") == ()


@pytest.mark.skipif(not synonyms.wordnet_available(), reason="WordNet corpus not installed")
def test_synonyms_exclude_the_source_lemma():
    """An inflected word must not be offered its own base form as a synonym."""
    assert "nag" not in synonyms.synonym_candidates("nagging", pos="v")
    assert "mostly" not in synonyms.synonym_candidates("mostly", pos="r")


@pytest.mark.skipif(not synonyms.wordnet_available(), reason="WordNet corpus not installed")
def test_dominant_pos_reports_part_of_speech():
    assert synonyms.dominant_pos("reduce") == "v"
    assert synonyms.dominant_pos("mostly") == "r"


@pytest.mark.skipif(not synonyms.wordnet_available(), reason="WordNet corpus not installed")
def test_pos_synonym_substitution_only_touches_modifiers():
    """WordNet synonymy must never rewrite a verb or noun (the clause's core)."""
    import random

    from ai_engine.transforms import PosSynonymSubstitution

    transform = PosSynonymSubstitution(1.0)
    text = "They can significantly reduce the risk of chronic disease."
    result = transform.apply(text, random.Random(0))
    assert all(change.source.lower() not in {"reduce", "risk", "disease"} for change in result.changes)


def test_coach_reports_quality_signals(client):
    body = client.post("/api/v1/coach", json={"text": TEXT, "max_attempts": 2}).json()
    final = body["final"]
    assert "available" in final["semantic"]
    assert "issue_count" in final["grammar"]
    assert "available" in final["perplexity"]
    assert "available" in body["source"]["perplexity"]
    assert "semantic" in body["attempts"][0]
    assert any("advisory" in caveat for caveat in body["caveats"])


def test_detector_overview_lists_quality_extras(client):
    extras = client.get("/api/v1/models/detectors").json()["quality_extras"]
    assert set(extras) == {"perplexity", "semantic_similarity", "grammar", "wordnet_synonyms"}
    for entry in extras.values():
        assert "available" in entry
        assert "install" in entry


def test_engine_stays_deterministic_with_extra_transform(engine, config):
    config.mode = WritingMode.PARAPHRASE
    assert engine.process(TEXT, config).text == engine.process(TEXT, config).text


def test_memory_probe_is_advisory():
    free = memory.available_memory_mb()
    assert free is None or isinstance(free, int)
    # A zero-byte requirement is always satisfiable, and an unmeasurable host
    # must never block a signal.
    assert memory.has_free_memory(0) is True


@pytest.mark.skipif(not perplexity.perplexity_available(), reason="extras missing")
def test_perplexity_skips_when_memory_is_tight(monkeypatch):
    monkeypatch.setattr(perplexity, "has_free_memory", lambda _mb: False)
    monkeypatch.setattr(perplexity, "roomy", lambda: False)
    perplexity._load.cache_clear()
    result = perplexity.compute_perplexity(TEXT)
    assert result["perplexity"] is None
    assert "free memory" in result["note"]


@pytest.mark.skipif(not similarity.similarity_available(), reason="extras missing")
def test_similarity_skips_when_memory_is_tight(monkeypatch):
    monkeypatch.setattr(similarity, "has_free_memory", lambda _mb: False)
    similarity._load.cache_clear()
    result = similarity.semantic_similarity(TEXT, TEXT)
    assert result["score"] is None
    assert "RAM" in result["note"]
