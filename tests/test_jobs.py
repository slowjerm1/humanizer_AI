"""Background job queue: submit, poll, stream and cancel."""

from __future__ import annotations

import json
import time

_TERMINAL = {"done", "failed", "cancelled", "interrupted"}


def _wait(client, job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/v1/jobs/{job_id}").json()
        if body["status"] in _TERMINAL:
            return body
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish: {body}")


def test_write_job_runs_and_returns_a_result(client):
    submitted = client.post(
        "/api/v1/jobs/write",
        json={"text": "It is important to note that the results are significant.", "mode": "human_written"},
    )
    assert submitted.status_code == 200
    queued = submitted.json()
    assert queued["kind"] == "write"
    assert queued["status"] in {"queued", "running", "done"}

    finished = _wait(client, queued["id"])
    assert finished["status"] == "done"
    assert finished["result"]["text"]
    assert finished["completed"] == 1


def test_batch_job_reports_each_item(client):
    submitted = client.post(
        "/api/v1/jobs/batch",
        json={
            "items": [
                {"text": "Moreover, the landscape is changing.", "mode": "human_written"},
                {"text": "Furthermore, this is pivotal.", "mode": "human_written"},
            ]
        },
    )
    assert submitted.status_code == 200
    job_id = submitted.json()["id"]
    assert submitted.json()["total"] == 2

    finished = _wait(client, job_id)
    assert finished["status"] == "done"
    assert finished["completed"] == 2
    items = finished["result"]["items"]
    assert len(items) == 2
    assert all(item["ok"] for item in items)
    assert all(item["result"]["text"] for item in items)


def test_job_events_stream_until_terminal(client):
    job_id = client.post(
        "/api/v1/jobs/write", json={"text": "In conclusion, it is crucial.", "mode": "human_written"}
    ).json()["id"]

    events: list[dict] = []
    with client.stream("GET", f"/api/v1/jobs/{job_id}/events") as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            events.append(json.loads(line[len("data: "):]))
            if events[-1].get("status") in _TERMINAL:
                break

    assert events, "expected at least one streamed event"
    assert events[-1]["status"] == "done"
    assert events[-1]["result"]["text"]


def test_job_stats_and_listing(client):
    client.post("/api/v1/jobs/write", json={"text": "Additionally, this matters.", "mode": "human_written"})
    stats = client.get("/api/v1/jobs/stats")
    assert stats.status_code == 200
    assert stats.json()["total"] >= 1

    listing = client.get("/api/v1/jobs")
    assert listing.status_code == 200
    assert listing.json()["count"] >= 1


def test_missing_job_returns_404(client):
    assert client.get("/api/v1/jobs/does-not-exist").status_code == 404
    assert client.post("/api/v1/jobs/does-not-exist/cancel").status_code == 404


def test_cancelling_a_finished_job_is_a_no_op(client):
    job_id = client.post(
        "/api/v1/jobs/write", json={"text": "This is a short sentence.", "mode": "human_written"}
    ).json()["id"]
    _wait(client, job_id)
    cancelled = client.post(f"/api/v1/jobs/{job_id}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "done"
