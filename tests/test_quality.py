from ai_engine.comparison import compare_texts, text_similarity
from ai_engine.quality import quality_check


def test_unchanged_text_passes():
    text = "The study (Davis et al., 2024) found a 12.5% increase in WERS scores."
    report = quality_check(text, text)
    assert report["summary"]["status"] == "pass"


def test_changed_citations_and_numbers_are_flagged():
    original = "The study (Davis et al., 2024) found a 12.5% increase."
    revised = "The study (Smith, 2020) found a 15% increase."
    report = quality_check(original, revised)
    checks = {check["check"]: check for check in report["checks"]}
    assert checks["citation_preservation"]["status"] == "warn"
    assert checks["numerical_consistency"]["status"] == "warn"
    assert report["summary"]["errors"] >= 2


def test_truncation_flagged():
    original = "word " * 200
    revised = "word " * 20
    report = quality_check(original, revised)
    checks = {check["check"]: check for check in report["checks"]}
    assert checks["output_completeness"]["status"] == "warn"


def test_sentence_initial_words_are_not_treated_as_names():
    """Rewriting a sentence opener must not look like a lost proper noun."""
    original = "Moreover, the method works well. It is fast and reliable."
    revised = "The method works well. It is fast and reliable."
    report = quality_check(original, revised)
    checks = {check["check"]: check for check in report["checks"]}
    assert checks["named_entity_consistency"]["status"] == "pass"
    assert report["summary"]["status"] == "pass"


def test_lost_proper_nouns_are_still_flagged():
    original = "We visited Leeds and York last summer."
    revised = "We visited the cities last summer."
    report = quality_check(original, revised)
    checks = {check["check"]: check for check in report["checks"]}
    assert checks["named_entity_consistency"]["status"] == "warn"
    assert set(checks["named_entity_consistency"]["evidence"]) >= {"Leeds", "York"}


def test_sentence_initial_multiword_names_are_kept():
    original = "New York is a large city."
    revised = "The city is large."
    report = quality_check(original, revised)
    checks = {check["check"]: check for check in report["checks"]}
    assert checks["named_entity_consistency"]["status"] == "warn"
    assert "New York" in checks["named_entity_consistency"]["evidence"]


def test_comparison_similarity_and_diff():
    original = "The committee was established in 1990. It has 25 members."
    revised = "The committee was created in 1990. It has 25 members and meets annually."
    result = compare_texts(original, revised)
    assert result["summary"]["changed_segments"] >= 1
    assert "<ins>" in result["diff_html"]
    assert result["similarity"]["content_cosine"] > 0.5
    assert text_similarity(original, original)["content_jaccard"] == 1.0