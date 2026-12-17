"""Optional CrewAI backend: it must never break the pipeline when absent."""

from __future__ import annotations

from ai_engine.adapters.crew import CrewAdapter, crew_available
from backend.app.services import model_service


def test_crew_adapter_status_shape():
    status = CrewAdapter().status()
    assert status["name"] == "CrewAI Multi-Agent"
    assert isinstance(status["available"], bool)
    assert status["installed"] == crew_available()
    assert "install" in status


def test_crew_absent_reports_unavailable():
    adapter = CrewAdapter()
    if not crew_available():
        # No CrewAI in the default environment: the adapter must degrade, not raise.
        assert adapter.available() is False
        assert model_service.get_writer_chain(use_crew=True) == []


def test_crew_status_surfaced(client):
    body = client.get("/api/v1/models/status").json()
    assert "crew_llm" in body
    assert {"installed", "available"} <= set(body["crew_llm"])


def test_write_accepts_use_crew_flag(client):
    response = client.post(
        "/api/v1/write",
        json={
            "text": "Climate change is a pressing challenge facing the world today.",
            "use_crew": True,
        },
    )
    assert response.status_code == 200
    # Without CrewAI installed the request still returns a deterministic rewrite.
    assert response.json()["text"]
