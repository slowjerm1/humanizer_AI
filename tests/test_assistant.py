"""Tests for readiness audit, rewrite-and-verify, originality and quotes."""

from __future__ import annotations

from ai_engine.readiness import readiness_audit
from ai_engine.textutils import words
from ai_engine.transforms import MarkerCleanup, SentenceSplit

RILEY = (
    "Climate change is one of the most pressing challenges facing the world today. It refers to "
    "long-term changes in temperature, rainfall, wind patterns, and other elements of the Earth's "
    "climate system. Although climate change can occur naturally, scientific evidence indicates "
    "that human activities have accelerated global warming. Furthermore, it is important to note "
    "that mitigation strategies play a crucial role in addressing these impacts."
)


def test_readiness_reports_actionable_findings():
    audit = readiness_audit(RILEY)
    assert audit["word_count"] > 50
    keys = {finding["key"] for finding in audit["findings"]}
    assert "formulaic_phrases" in keys
    for finding in audit["findings"]:
        assert finding["severity"] in {"high", "medium", "low"}
        assert finding["action"]
    # The audit must never present itself as a detector verdict.
    assert "not a verdict" in audit["note"].lower()


def test_readiness_is_deterministic():
    assert readiness_audit(RILEY) == readiness_audit(RILEY)


def test_readiness_endpoint(client):
    response = client.post("/api/v1/readiness", json={"text": RILEY})
    assert response.status_code == 200
    assert response.json()["word_count"] > 0


def test_detection_includes_readiness(client):
    body = client.post("/api/v1/detect", json={"text": RILEY}).json()
    assert "readiness" in body
    without = client.post(
        "/api/v1/detect", json={"text": RILEY, "include_readiness": False, "include_sentences": False}
    ).json()
    assert "readiness" not in without or without.get("cached") is False


def test_coach_improves_audit_and_preserves_facts(client):
    response = client.post(
        "/api/v1/coach",
        json={"text": RILEY, "max_attempts": 3, "min_severity": "medium"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["attempts"]
    assert body["final"]["detector_score"] <= body["source"]["detector_score"]
    assert body["final"]["readiness"]["high_count"] <= body["source"]["readiness"]["high_count"]
    # Numbers and proper nouns survive the loop.
    for token in ("Earth", "temperature", "warming"):
        assert token in body["final"]["text"]
    assert body["stop_reason"] in {"clean", "no_change", "no_further_action", "attempt_budget_exhausted"}
    assert any("Other detectors were not checked" in caveat for caveat in body["caveats"])


def test_coach_does_not_invent_facts(client):
    body = client.post("/api/v1/coach", json={"text": RILEY, "max_attempts": 2}).json()
    assert "1990" not in body["final"]["text"]


def test_plagiarism_detects_local_copy(client):
    source = (
        "Climate change is one of the most pressing challenges facing the world today. It refers "
        "to long-term changes in temperature and rainfall across the planet."
    )
    response = client.post(
        "/api/v1/plagiarism/check",
        json={
            "text": "My essay notes that " + source + " This framing is common.",
            "sources": [{"name": "reference.txt", "text": source}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["level"] in {"moderate", "high"}
    assert body["matches"][0]["source"] == "reference.txt"
    assert body["longest_match_words"] >= 20
    assert "does not search the web" in body["scope"]


def test_plagiarism_requires_sources(client):
    response = client.post("/api/v1/plagiarism/check", json={"text": "Some text.", "sources": []})
    assert response.status_code == 400
    assert "never searches the web" in response.json()["detail"]


def test_plagiarism_folder_sources(client, tmp_path):
    (tmp_path / "a.txt").write_text(RILEY)
    response = client.post(
        "/api/v1/plagiarism/check",
        json={"text": RILEY, "folder": str(tmp_path)},
    )
    assert response.status_code == 200
    assert response.json()["sources_checked"] == 1


def test_quotes_are_located(client):
    text = 'She writes that "every measurement was double checked" before publishing.'
    body = client.post("/api/v1/quotes", json={"text": text}).json()
    assert body["count"] == 1
    assert "attributed third-party text" in body["note"]


def test_hyphenated_words_stay_whole():
    assert "long-term" in words("a long-term change")
    assert "state-of-the-art" in words("state-of-the-art model")


def test_split_never_fragments_a_serial_list():
    sentence = (
        "The consequences of climate change affect ecosystems, economies, public health, "
        "and the daily lives of communities across the world."
    )
    assert SentenceSplit(1.0)._split_point(sentence) is None


def test_split_still_splits_a_real_clause():
    sentence = (
        "The report was delayed for several weeks, and the committee reviewed every figure "
        "carefully before it was published."
    )
    assert SentenceSplit(1.0)._split_point(sentence) is not None


def test_marker_cleanup_unstacks_openers():
    import random

    cleanup = MarkerCleanup()
    assert cleanup.apply("Plus, especially, mitigation matters.", random.Random(0)).text == (
        "Plus, mitigation matters."
    )
    assert cleanup.apply("Also, notably, the data shows this.", random.Random(0)).text == (
        "Also, the data shows this."
    )
    assert cleanup.apply("Ordinary sentence.", random.Random(0)).text == "Ordinary sentence."
