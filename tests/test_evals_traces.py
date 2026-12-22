"""Observability (run traces) and quality-eval endpoints."""

from __future__ import annotations


def test_evals_samples(client):
    response = client.get("/api/v1/evals/samples")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] >= 4
    labels = {sample["label"] for sample in body["samples"]}
    assert labels == {"ai", "human"}


def test_evals_suite_is_measured_and_deterministic(client):
    response = client.get("/api/v1/evals/suite")
    assert response.status_code == 200
    report = response.json()
    assert report["grade"] in {"pass", "review"}
    gates = {gate["name"]: gate["ok"] for gate in report["gates"]}
    assert gates["determinism"] is True
    assert gates["meaning_preservation"] is True
    # Steady-state latency must exclude the one-off cold start.
    assert "warmup" in report["latency_ms"]
    for mode, stats in report["modes"].items():
        assert stats["determinism_rate"] == 1.0, mode
        assert stats["preservation_errors"] == 0, mode


def test_evals_suite_rejects_unknown_mode(client):
    response = client.get("/api/v1/evals/suite", params={"modes": "not_a_mode"})
    assert response.status_code == 400


def test_write_and_detect_emit_traces(client, sample_ai_text):
    written = client.post("/api/v1/write", json={"text": sample_ai_text})
    assert written.status_code == 200
    trace_id = written.json()["trace_id"]
    assert trace_id

    client.post("/api/v1/detect", json={"text": sample_ai_text})

    listing = client.get("/api/v1/traces")
    assert listing.status_code == 200
    kinds = {trace["kind"] for trace in listing.json()["traces"]}
    assert {"writing", "detection"} <= kinds

    single = client.get(f"/api/v1/traces/{trace_id}")
    assert single.status_code == 200
    body = single.json()
    assert body["kind"] == "writing"
    # Only a fingerprint of the input is stored, never the raw text.
    assert body["text_sha256"] and "text" not in body

    summary = client.get("/api/v1/traces/summary")
    assert summary.status_code == 200
    assert summary.json()["total"] >= 2


def test_missing_trace_returns_404(client):
    assert client.get("/api/v1/traces/does-not-exist").status_code == 404
