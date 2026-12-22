"""Versioned prompt registry and model registry (versions, metrics, rollback)."""

from __future__ import annotations


def test_prompts_are_seeded_and_listed(client):
    response = client.get("/api/v1/prompts")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] >= 1
    names = {entry["name"] for entry in body["prompts"]}
    # Every writing mode's instruction plus the generic default is registered.
    assert "human_written" in names
    assert "rewrite.default" in names
    for entry in body["prompts"]:
        assert entry["active_version"] is not None
        assert entry["versions"]


def test_prompt_version_can_be_created_and_rolled_back(client):
    base = client.get("/api/v1/prompts/human_written")
    assert base.status_code == 200
    first_version = base.json()["version"]

    created = client.post(
        "/api/v1/prompts/human_written",
        json={"content": "Rewrite like a specific person; vary rhythm sharply.", "notes": "test"},
    )
    assert created.status_code == 200
    assert created.json()["version"] == first_version + 1

    active = client.get("/api/v1/prompts/human_written")
    assert active.json()["version"] == first_version + 1

    rolled_back = client.post(
        "/api/v1/prompts/human_written/activate", json={"version": first_version}
    )
    assert rolled_back.status_code == 200
    assert client.get("/api/v1/prompts/human_written").json()["version"] == first_version


def test_prompt_version_rejects_empty_content(client):
    response = client.post("/api/v1/prompts/human_written", json={"content": ""})
    assert response.status_code == 422


def test_activating_unknown_prompt_version_returns_404(client):
    response = client.post("/api/v1/prompts/human_written/activate", json={"version": 9999})
    assert response.status_code == 404


def test_writing_trace_records_prompt_version(client, sample_ai_text):
    written = client.post(
        "/api/v1/write", json={"text": sample_ai_text, "mode": "human_written"}
    )
    assert written.status_code == 200
    trace_id = written.json()["trace_id"]

    trace = client.get(f"/api/v1/traces/{trace_id}").json()
    assert isinstance(trace["prompt_version"], str)
    assert trace["prompt_version"].startswith("human_written@v")


def test_registry_lists_the_served_models(client):
    response = client.get("/api/v1/registry/models")
    assert response.status_code == 200
    body = response.json()
    names = {entry["name"] for entry in body["models"]}
    assert {"writer.deterministic", "detector.default"} <= names
    for entry in body["models"]:
        assert entry["active_version"]
        assert entry["versions"][0]["is_active"] in {True, False}


def test_registry_register_activate_and_rollback(client):
    name = "unit-test-model"
    first = client.post(
        "/api/v1/registry/models",
        json={"name": name, "version": "1", "kind": "detection_classifier", "activate": True},
    )
    assert first.status_code == 200
    second = client.post(
        "/api/v1/registry/models",
        json={
            "name": name,
            "version": "2",
            "kind": "detection_classifier",
            "metrics": {"roc_auc": 0.91},
            "activate": True,
        },
    )
    assert second.status_code == 200

    versions = client.get(f"/api/v1/registry/models/{name}").json()
    assert versions["active_version"] == "2"

    rollback = client.post(f"/api/v1/registry/models/{name}/rollback")
    assert rollback.status_code == 200
    assert rollback.json()["activated"]["version"] == "1"
    assert client.get(f"/api/v1/registry/models/{name}").json()["active_version"] == "1"

    metrics = client.post(
        f"/api/v1/registry/models/{name}/versions/1/metrics",
        json={"metrics": {"precision": 0.8}},
    )
    assert metrics.status_code == 200
    assert metrics.json()["metrics"]["precision"] == 0.8


def test_registry_rollback_on_unknown_model_returns_404(client):
    assert client.post("/api/v1/registry/models/nope/rollback").status_code == 404


def test_drift_reports_availability(client):
    response = client.get("/api/v1/registry/drift")
    assert response.status_code == 200
    body = response.json()
    assert "available" in body
    if not body["available"]:
        assert "reason" in body
