import pytest
from fastapi.testclient import TestClient

from ai_engine.config import WritingMode
from backend.app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["third_party_llm"] is False


def test_config_and_modes(client):
    config = client.get("/api/v1/config").json()
    assert any(mode["id"] == "human_written" for mode in config["modes"])
    modes = client.get("/api/v1/modes").json()
    assert len(modes["modes"]) == len(WritingMode)


def test_write_endpoints(client):
    payload = {
        "text": "Furthermore, it is important to note that we utilize this method.",
        "language": "american_english",
    }
    written = client.post("/api/v1/write", json=payload)
    assert written.status_code == 200
    body = written.json()
    assert "use" in body["text"].lower()
    assert body["quality"]["summary"]["status"] in {"pass", "review", "fail"}

    humanized = client.post("/api/v1/humanize", json=payload).json()
    assert humanized["mode"] == "human_written"
    paraphrased = client.post("/api/v1/paraphrase", json=payload).json()
    assert paraphrased["mode"] == "paraphrase"
    academic = client.post("/api/v1/academic", json=payload).json()
    assert academic["mode"] == "academic"


def test_detection_and_report(client):
    response = client.post(
        "/api/v1/detect",
        json={"text": "Furthermore, it is important to note that the framework plays a crucial role. Moreover, the results demonstrate a comprehensive approach."},
    )
    assert response.status_code == 200
    report = response.json()
    assert 0 <= report["score"] <= 100
    assert report["report_id"]
    fetched = client.get(f"/api/v1/detect/report/{report['report_id']}")
    assert fetched.status_code == 200
    html = client.get(f"/api/v1/detect/report/{report['report_id']}/html")
    assert html.status_code == 200
    assert "AI DETECTION REPORT" in html.text


def test_detection_report_pdf(client):
    report = client.post(
        "/api/v1/detect",
        json={"text": "Furthermore, the framework demonstrates a comprehensive approach to evaluation."},
    ).json()
    response = client.get(f"/api/v1/detect/report/{report['report_id']}/pdf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")


def test_writing_evaluation(client):
    response = client.post(
        "/api/v1/evaluate/writing",
        json={
            "text": "Furthermore, it is important to note that we utilize this method. The committee was established in 1990 and comprises numerous members.",
            "modes": ["human_written", "simple", "academic"],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert [mode["mode"] for mode in body["modes"]] == [
        "human_written",
        "simple",
        "academic",
    ]
    assert "Detector scores are intentionally excluded" in body["note"]
    assert all("quality" in mode for mode in body["modes"])


def test_compare_and_quality(client):
    original = "The study (Davis et al., 2024) found a 12.5% increase."
    revised = "The study (Davis et al., 2024) found a 12.5% rise."
    comparison = client.post(
        "/api/v1/compare", json={"original": original, "revised": revised}
    )
    assert comparison.status_code == 200
    assert comparison.json()["similarity"]["content_cosine"] > 0.5
    quality = client.post(
        "/api/v1/quality/check", json={"original": original, "revised": revised}
    )
    assert quality.status_code == 200
    assert "checks" in quality.json()


def test_document_workflow(client):
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample.txt", b"The committee was established in 1990.\n\nIt has numerous members.", "text/plain")},
    )
    assert upload.status_code == 200
    document = upload.json()
    assert document["word_count"] > 0
    document_id = document["id"]

    fetched = client.get(f"/api/v1/documents/{document_id}")
    assert fetched.status_code == 200
    assert "numerous" in fetched.json()["text"]

    exported = client.get(f"/api/v1/documents/{document_id}/export?format=txt")
    assert exported.status_code == 200

    rewritten = client.post(
        f"/api/v1/documents/{document_id}/rewrite", json={"mode": "simple"}
    )
    assert rewritten.status_code == 200
    assert rewritten.json()["sections_processed"] >= 1

    assert client.delete(f"/api/v1/documents/{document_id}").status_code == 200


def test_batch_documents(client):
    response = client.post(
        "/api/v1/documents/batch",
        files=[
            ("files", ("first.txt", b"The committee was established in 1990.", "text/plain")),
            ("files", ("second.txt", b"It has numerous members.", "text/plain")),
        ],
        data={"operation": "extract"},
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 2
    assert all(item["status"] == "ok" for item in results)

    rewritten = client.post(
        "/api/v1/documents/batch",
        files=[("files", ("third.txt", b"Furthermore, we utilize this method.", "text/plain"))],
        data={"operation": "rewrite", "mode": "simple"},
    )
    assert rewritten.status_code == 200
    assert "text" in rewritten.json()["results"][0]

    invalid = client.post(
        "/api/v1/documents/batch",
        files=[("files", ("x.txt", b"text", "text/plain"))],
        data={"operation": "unknown"},
    )
    assert invalid.status_code == 400


def test_history_dashboard_and_models(client):
    history = client.get("/api/v1/history?kind=all&limit=5")
    assert history.status_code == 200
    assert "writing" in history.json()
    dashboard = client.get("/api/v1/dashboard")
    assert dashboard.status_code == 200
    assert "counts" in dashboard.json()
    status = client.get("/api/v1/models/status")
    assert status.status_code == 200
    assert status.json()["writing_engine"]["third_party_llm"] is False
    assert "available" in status.json()["ocr"]


def test_robustness_endpoints(client):
    attacks = client.get("/api/v1/robustness/attacks").json()
    assert len(attacks["attacks"]) == 10
    attacked = client.post(
        "/api/v1/robustness/attack",
        json={"text": "The color is nice.", "attack": "alternative_spelling"},
    )
    assert attacked.status_code == 200
    assert "colour" in attacked.json()["text"]
    evaluation = client.post(
        "/api/v1/robustness/evaluate",
        json={"text": "It is important to note that the framework plays a crucial role."},
    )
    assert evaluation.status_code == 200
    assert len(evaluation.json()["attacks"]) == 10


def test_custom_styles(client):
    created = client.post(
        "/api/v1/styles", json={"name": "Test style", "config": {"mode": "academic"}}
    )
    assert created.status_code == 200
    styles = client.get("/api/v1/styles").json()["styles"]
    assert any(style["name"] == "Test style" for style in styles)
    assert client.delete(f"/api/v1/styles/{created.json()['id']}").status_code == 200

def test_history_exposes_counts_and_pagination(client):
    response = client.get("/api/v1/history", params={"kind": "all", "limit": 5, "offset": 0})
    assert response.status_code == 200
    body = response.json()
    assert body["pagination"] == {"limit": 5, "offset": 0}
    assert {"writing", "detection", "comparison", "documents"} <= set(body["counts"])
    files = client.get("/api/v1/history", params={"kind": "files"})
    assert files.status_code == 200
    assert "documents" in files.json()
