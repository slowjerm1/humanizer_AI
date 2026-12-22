"""Tests for the LLM-default writer, the /undetectable best-of-N loop and the
accepted-pair feedback store."""

from __future__ import annotations

import dataclasses

from ai_engine.adversarial import HumanizerLoop, LearnedLexicon
from ai_engine.config import RewriteLevel, WritingConfig, WritingMode
from ai_engine.engine import WritingResult
from backend.app.core import config as config_module
from detection_engine.service import DetectionService

AI_TEXT = (
    "Furthermore, it is important to note that we utilize this method to "
    "facilitate the process. Moreover, the framework plays a crucial role in the "
    "evolving landscape of modern education. In conclusion, this comprehensive "
    "approach demonstrates significant potential across scenarios."
)


def _loop(engine, tmp_path) -> HumanizerLoop:
    return HumanizerLoop(
        engine=engine,
        detector=DetectionService(trained=False, use_transformer=False),
        learned=LearnedLexicon(tmp_path),
    )


def test_loop_honours_requested_mode(engine, tmp_path):
    """An explicit mode must not be silently forced to human_written."""
    loop = _loop(engine, tmp_path)
    base = WritingConfig(mode=WritingMode.ACADEMIC)
    assert loop._attempt_config(base, 0).mode == WritingMode.ACADEMIC

    result = loop.humanize_until_human(
        AI_TEXT,
        config=WritingConfig(mode=WritingMode.ACADEMIC, rewrite_level=RewriteLevel.MAX),
        max_attempts=2,
    )
    assert result.attempts, "expected at least one rewrite attempt"
    assert result.attempts[0].mode == "academic"


def test_undetectable_endpoint(client):
    response = client.post(
        "/api/v1/undetectable",
        json={"text": AI_TEXT, "target_ai_probability": 100.0, "max_attempts": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert {
        "original",
        "text",
        "ai_probability_before",
        "ai_probability_after",
        "target_ai_probability",
        "attempts",
        "stop_reason",
        "quality",
        "changes",
    } <= set(body)
    assert body["target_ai_probability"] == 100.0
    assert 0 <= body["ai_probability_after"] <= 100


def test_accepted_pair_roundtrip(client):
    payload = {
        "ai_text": "It is important to note that we utilize this method.",
        "human_text": "We use this method.",
        "mode": "human_written",
        "ai_probability_before": 88.0,
        "ai_probability_after": 21.5,
        "note": "accepted in test",
    }
    saved = client.post("/api/v1/models/accepted-pairs", json=payload)
    assert saved.status_code == 200
    body = saved.json()
    assert body["saved"] is True
    assert body["id"]
    assert body["stats"]["total"] >= 1

    listing = client.get("/api/v1/models/accepted-pairs")
    assert listing.status_code == 200
    data = listing.json()
    assert data["stats"]["total"] >= 1
    assert any(pair["human_excerpt"].startswith("We use") for pair in data["pairs"])


def test_llm_writer_is_default_when_ollama_available(client, monkeypatch):
    from backend.app.services import writing_service

    class FakeAdapter:
        name = "Fake Ollama"
        is_generative_llm = True
        third_party_llm = False
        model = "fake"

        def available(self) -> bool:
            return True

        def process(self, text, config):
            return WritingResult(
                original=text,
                text="REWRITTEN BY LOCAL LLM",
                config=config.to_dict(),
            )

    monkeypatch.setattr(writing_service, "get_ollama_adapter", FakeAdapter)
    monkeypatch.setattr(writing_service, "get_writer_chain", lambda **kwargs: [FakeAdapter()])
    # conftest pins the preference off for hermetic tests; turn it back on here
    # to prove the promotion path (settings is frozen, so swap in an enabled copy).
    enabled = dataclasses.replace(config_module.settings, prefer_local_llm_writer=True)
    monkeypatch.setattr(writing_service, "settings", enabled)

    response = client.post("/api/v1/write", json={"text": AI_TEXT})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "REWRITTEN BY LOCAL LLM"
    assert body["used_local_llm"] is True
    assert body["used_cloud_llm"] is False
