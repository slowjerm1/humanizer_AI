"""Rewriting only the sentences the user picks in the AI detector."""

from __future__ import annotations

import pytest

from ai_engine.config import RewriteLevel, WritingConfig, WritingMode
from backend.app.services import section_rewrite_service as service
from detection_engine.heuristics import score_sentence
from detection_engine.service import passage_spans

HUMAN = "I missed the 7 bus twice that week, so I walked."
TEXT = (
    "Teaching and Technology\n\n"
    "Moreover, it is important to note that students leverage these technologies to "
    "enhance their academic performance (Smith, 2021). " + HUMAN + "\n\n"
    "Furthermore, modern technology plays a crucial role in contemporary society."
)
FLAGGED = [1, 3]


def _rewrite(client, **body):
    return client.post("/api/v1/rewrite/sections", json={"text": TEXT, **body})


def test_passage_spans_keep_headings_and_paragraphs_apart():
    spans = passage_spans(TEXT)
    assert [span.text for span in spans][0] == "Teaching and Technology"
    assert len(spans) == 4
    assert all(TEXT[span.start : span.end] == span.text for span in spans)


def test_detect_reports_the_same_sentences_the_rewrite_uses(client):
    report = client.post("/api/v1/detect", json={"text": TEXT}).json()
    assert [item["text"] for item in report["sentences"]] == [
        span.text for span in passage_spans(TEXT)
    ]


@pytest.mark.parametrize("mode", ["academic", "human_written", "formal", "simple", "informal"])
def test_selected_sentences_end_up_reading_as_human(client, mode):
    response = _rewrite(client, sentences=FLAGGED, mode=mode)
    assert response.status_code == 200
    data = response.json()
    assert data["still_flagged"] == 0
    for item in data["sentences"]:
        assert item["score_before"] >= 40 > item["score_after"]
        assert score_sentence(item["rewritten"])["label"] == "human"
    # Citations survive, and nothing outside the selection moves.
    assert "(Smith, 2021)" in data["text"]
    assert data["text"].startswith("Teaching and Technology\n\n")
    assert HUMAN + "\n\n" in data["text"]


def test_only_the_selected_sentence_changes(client):
    data = _rewrite(client, sentences=[3], mode="academic").json()
    untouched = TEXT[: passage_spans(TEXT)[3].start]
    assert data["text"] == untouched + data["sentences"][0]["rewritten"]


def test_human_sentence_is_left_alone(client):
    data = _rewrite(client, sentences=[2], mode="academic").json()
    assert data["text"] == TEXT
    assert data["sentences"][0]["changed"] is False


@pytest.mark.parametrize("sentences", [[99], [-1]])
def test_stale_sentence_numbers_are_rejected(client, sentences):
    assert _rewrite(client, sentences=sentences).status_code in (400, 422)


def test_document_spelling_is_kept(client):
    text = "Globalization grew. Furthermore, globalization plays a crucial role in modern trade."
    data = client.post(
        "/api/v1/rewrite/sections",
        json={"text": text, "sentences": [1], "language": "british_english"},
    ).json()
    assert data["sentences"][0]["changed"]
    assert "globalisation" not in data["text"].lower()


def test_sentence_that_cannot_be_fixed_is_reported(client, monkeypatch):
    monkeypatch.setattr(service, "_candidates", lambda *args: iter(()))
    monkeypatch.setattr(service, "_improve_in_place", lambda text, *args: text)
    data = _rewrite(client, sentences=[3]).json()
    assert data["text"] == TEXT
    assert data["still_flagged"] == 1


def test_unsafe_candidates_are_never_used(client, monkeypatch):
    # Drops the citation, so a lower score must not win.
    monkeypatch.setattr(
        service,
        "_candidates",
        lambda *args: iter(["Students use these tools to do better in their academic work now."]),
    )
    data = _rewrite(client, sentences=[1]).json()
    assert "do better in their academic work" not in data["text"]
    assert "(Smith, 2021)" in data["text"]


def test_curated_rewrites_do_not_swap_words_blindly(engine):
    source = "It has also shown that the use of renewable energy matters."
    for mode in (WritingMode.ACADEMIC, WritingMode.FORMAL, WritingMode.INFORMAL):
        config = WritingConfig(
            mode=mode, rewrite_level=RewriteLevel.MAX, extra={"curated_only": True}
        )
        output = engine.process(source, config).text
        assert "employ of" not in output
        assert "also" in output
