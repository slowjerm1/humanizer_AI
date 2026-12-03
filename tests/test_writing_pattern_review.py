from backend.app.services.writing_pattern_review import scan_writing_patterns


def test_scan_returns_sentence_offsets_and_explanations():
    text = (
        "The model was evaluated on 120 records. "
        "The findings offer valuable insights into the comprehensive understanding "
        "of the issue. Furthermore, this plays a crucial role in the process."
    )
    report = scan_writing_patterns(text)
    assert report["flagged_count"] >= 1
    item = report["items"][0]
    assert text[item["start"]:item["end"]] == item["text"]
    assert item["reasons"]
    assert "not AI-authorship findings" in report["notice"]


def test_scan_does_not_flag_plain_specific_sentence_without_review_patterns():
    report = scan_writing_patterns(
        "The dataset contained 120 patient records collected between January and March."
    )
    assert report["items"] == []
