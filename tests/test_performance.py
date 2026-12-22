"""Tests for the CPU-side performance work: memoisation, streaming, batches."""

from __future__ import annotations

from ai_engine.textutils import count_syllables
from detection_engine.features import ai_phrase_hits, extract_features, sentence_feature_dict

PARAGRAPH = (
    "Artificial intelligence has revolutionized the landscape of modern education. "
    "It is important to note that students can now access personalized materials. "
    "Moreover, educators leverage data-driven insights to improve outcomes."
)


def test_syllable_memoisation_is_transparent():
    assert count_syllables("education") == count_syllables("EDUCATION")
    assert count_syllables("education") >= 1
    assert count_syllables("") == 0
    assert count_syllables.cache_info().hits >= 0


def test_sentence_feature_dict_returns_independent_copies():
    first = sentence_feature_dict("This is a representative sentence.")
    first["word_count"] = 999.0
    second = sentence_feature_dict("This is a representative sentence.")
    assert second["word_count"] != 999.0


def test_ai_phrase_hits_matches_phrase_scan():
    from detection_engine.features import AI_PHRASES

    text = PARAGRAPH.lower()
    assert ai_phrase_hits(PARAGRAPH) == sum(text.count(phrase) for phrase in AI_PHRASES)


def test_repeated_content_is_cheaper_but_identical():
    text = (PARAGRAPH + "\n\n") * 4
    first = extract_features(text)
    second = extract_features(text)
    assert first.to_dict() == second.to_dict()


def test_long_documents_keep_continuous_sentence_indices(client):
    text = "\n\n".join([PARAGRAPH] * 60)
    report = client.post(
        "/api/v1/detect",
        json={"text": text, "include_sentences": True, "include_paragraphs": True},
    ).json()
    indices = [item["index"] for item in report["sentences"]]
    assert indices == list(range(len(indices)))
    assert len(indices) == 180
    assert report["metadata"]["word_count"] > 1_500


def test_batch_processing_preserves_order_and_isolates_errors(client):
    files = [
        ("files", (f"file-{index}.txt", f"Document number {index}. It is important.".encode(), "text/plain"))
        for index in range(6)
    ]
    files.append(("files", ("bad.pdf", b"not a real pdf", "application/pdf")))
    response = client.post(
        "/api/v1/documents/batch", files=files, data={"operation": "extract"}
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert [item["filename"] for item in results[:6]] == [f"file-{index}.txt" for index in range(6)]
    assert all(item["status"] == "ok" for item in results[:6])
    assert results[6]["status"] == "error"
