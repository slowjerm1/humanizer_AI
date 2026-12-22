"""Hybrid retrieval: indexing, grounded citations and the search endpoint."""

from __future__ import annotations

OTTTERS = (
    "River otters are semi-aquatic mammals that live along freshwater banks.\n\n"
    "They are most active at dusk and dawn, when they hunt fish, crayfish and frogs. "
    "A healthy river needs clean water, shaded banks and plenty of cover, because "
    "otters will not stay where they cannot den.\n\n"
    "Conservation work on the river has focused on removing weirs and replanting "
    "the bank, which restored the otters' habitat over four seasons."
)

QUANTUM = (
    "Variational quantum algorithms approximate the ground state of a Hamiltonian on "
    "near-term hardware.\n\n"
    "The optimiser adjusts circuit parameters to minimise an expectation value, and "
    "gradient estimation dominates the runtime. Barren plateaus make the landscape "
    "hard to navigate as the number of qubits grows.\n\n"
    "Error mitigation, not error correction, is the practical approach on current devices."
)


def _upload(client, filename: str, text: str) -> str:
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": (filename, text.encode("utf-8"), "text/plain")},
    )
    assert response.status_code == 200
    return response.json()["id"]


def _index(client, document_id: str) -> dict:
    response = client.post("/api/v1/retrieval/index", json={"document_id": document_id})
    assert response.status_code == 200
    return response.json()


def test_chunk_offsets_map_back_to_the_source_text():
    from backend.app.services import retrieval_service

    chunks = retrieval_service._chunks(OTTTERS)
    assert chunks
    for chunk in chunks:
        sliced = OTTTERS[chunk["start_offset"] : chunk["end_offset"]]
        assert sliced == chunk["text"]
        assert chunk["word_count"] > 0


def test_indexing_a_document_stores_passages(client):
    document_id = _upload(client, "otters.txt", OTTTERS)
    result = _index(client, document_id)
    assert result["document_id"] == document_id
    assert result["chunks"] >= 1
    assert result["backend"]

    stats = client.get("/api/v1/retrieval/stats").json()
    assert stats["chunks"] >= 1
    assert stats["indexed"] is True


def test_search_returns_a_grounded_citation(client):
    document_id = _upload(client, "otters_search.txt", OTTTERS)
    _index(client, document_id)

    body = client.post(
        "/api/v1/retrieval/search",
        json={"query": "river otter habitat", "limit": 3, "document_ids": [document_id]},
    ).json()
    assert body["count"] >= 1
    top = body["results"][0]
    assert top["document_id"] == document_id
    assert top["filename"] == "otters_search.txt"
    assert top["citation"].startswith("otters_search.txt")
    # The citation is grounded: the cited span really is in the source document.
    span = OTTTERS[top["start_offset"] : top["end_offset"]]
    assert "otter" in span.lower() or "river" in span.lower()


def test_search_discriminates_between_documents(client):
    otters_id = _upload(client, "otters_disc.txt", OTTTERS)
    quantum_id = _upload(client, "quantum_disc.txt", QUANTUM)
    _index(client, otters_id)
    _index(client, quantum_id)

    body = client.post(
        "/api/v1/retrieval/search",
        json={
            "query": "qubits and barren plateaus",
            "document_ids": [otters_id, quantum_id],
        },
    ).json()
    assert body["count"] >= 1
    assert body["results"][0]["document_id"] == quantum_id


def test_search_can_be_limited_to_named_documents(client):
    otters_id = _upload(client, "otters_scope.txt", OTTTERS)
    quantum_id = _upload(client, "quantum_scope.txt", QUANTUM)
    _index(client, otters_id)
    _index(client, quantum_id)

    body = client.post(
        "/api/v1/retrieval/search",
        json={"query": "optimiser circuit", "document_ids": [quantum_id]},
    ).json()
    assert body["results"]
    assert all(result["document_id"] == quantum_id for result in body["results"])


def test_blank_query_is_rejected(client):
    assert client.post("/api/v1/retrieval/search", json={"query": "   "}).status_code == 400


def test_reindex_rebuilds_the_whole_library(client):
    _upload(client, "otters_reindex.txt", OTTTERS)
    body = client.post("/api/v1/retrieval/index").json()
    assert body["documents"] >= 1
    assert body["chunks"] >= 1


def test_deleting_a_document_removes_its_passages(client):
    document_id = _upload(client, "otters_delete.txt", OTTTERS)
    _index(client, document_id)
    before = client.get("/api/v1/retrieval/stats").json()["chunks"]

    assert client.delete(f"/api/v1/documents/{document_id}").status_code == 200

    after = client.get("/api/v1/retrieval/stats").json()["chunks"]
    assert after < before
    body = client.post(
        "/api/v1/retrieval/search", json={"query": "otter", "document_ids": [document_id]}
    ).json()
    assert body["results"] == []


def test_indexing_an_unknown_document_is_a_404(client):
    response = client.post("/api/v1/retrieval/index", json={"document_id": "missing-doc"})
    assert response.status_code == 404


def test_embeddings_are_normalised_and_comparable():
    from ai_engine import embeddings

    vectors = embeddings.embed_texts(["river otter habitat", "quantum circuit optimiser"])
    assert len(vectors) == 2
    assert len(vectors[0]) == len(vectors[1])
    norm = sum(component * component for component in vectors[0]) ** 0.5
    assert 0.99 <= norm <= 1.01
    same = embeddings.embed_texts(["river otter habitat"])[0]
    assert embeddings.cosine(vectors[0], same) > 0.99
