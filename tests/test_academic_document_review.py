from backend.app.services.academic_document_review import (
    compare_preservation,
    scan_academic_document,
)


def test_academic_scan_reports_structure_and_protected_content():
    text = (
        "1 Introduction\n\n"
        "Smith and Jones (2024) report that the model achieved 94.6% accuracy. "
        "The result suggests that the approach may be useful because it improves "
        "classification performance. The NHS and MRI datasets were examined.\n\n"
        "2 Methodology\n\n"
        "The study used 120 participants and reported the findings in Table 2."
    )
    report = scan_academic_document(text)
    assert report["metrics"]["word_count"] > 20
    assert report["metrics"]["section_count"] == 2
    assert report["protected_content"]["citations"] == ["(2024)"] or "(2024)" in report["protected_content"]["citations"][0]
    assert "94.6%" in report["protected_content"]["numbers_and_units"]
    assert "NHS" in report["protected_content"]["acronyms"]
    assert report["scan_type"] == "academic_document_quality"


def test_preservation_check_flags_removed_citation_number_and_quote():
    original = 'Smith (2023) reported 87.5% accuracy and stated "the result was significant".'
    revised = "The study reported strong accuracy."
    report = compare_preservation(original, revised)
    assert report["all_protected_content_retained"] is False
    statuses = {item["category"]: item["status"] for item in report["checks"]}
    assert statuses["citations"] == "review"
    assert statuses["numbers_and_units"] == "review"
    assert statuses["quotations"] == "review"


def test_preservation_check_passes_when_protected_spans_are_retained():
    original = "The NHS dataset contained 120 records (Smith, 2024) and 94% were complete."
    revised = "The NHS dataset contained 120 records (Smith, 2024), with 94% completeness."
    report = compare_preservation(original, revised)
    assert report["all_protected_content_retained"] is True
