from ai_engine.comparative_evaluation import compare_output, protected_span_report


def test_protected_span_report_uses_exact_multiset_retention():
    source = "The study (Davis et al., 2024) reported 12.5% across 40 cases. See https://example.org."
    output = "The study (Davis et al., 2024) reported 12.5% across 40 cases."
    report = protected_span_report(source, output)
    assert report["groups"]["citations"]["recall"] == 1.0
    assert report["groups"]["numbers"]["recall"] == 1.0
    assert report["groups"]["urls"]["recall"] == 0.0
    assert report["exact_recall"] < 1.0


def test_compare_output_has_metrics_and_blank_human_review():
    source = "The results (Smith et al., 2025) showed a 14% increase in 25 cases."
    report = compare_output(source, source, "test-tool", "case-1", 12.5)
    assert report["protected_spans"]["exact_recall"] == 1.0
    assert report["lexical_overlap"]["multiset_recall"] == 1.0
    assert report["elapsed_ms"] == 12.5
    assert report["human_review"]["meaning_preservation_1_to_5"] is None
    assert "not semantic similarity" in report["interpretation_note"]
