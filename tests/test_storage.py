"""Tests for the local cache, SQLite tuning and maintenance surface."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.app.database import db
from backend.app.services import cache_service


@pytest.fixture()
def isolated_cache(tmp_path, monkeypatch):
    settings = SimpleNamespace(
        storage_dir=tmp_path,
        cache_enabled=True,
        cache_ttl_seconds=3600,
        cache_max_entries=3,
        cache_max_mb=0,
    )
    monkeypatch.setattr(cache_service, "settings", settings, raising=False)
    db.init_db()
    return settings


def test_cache_roundtrip_and_stats(isolated_cache):
    key = cache_service.make_key({"a": 1})
    assert cache_service.get("detection", key) is None
    assert cache_service.set("detection", key, {"score": 0.42}) is True
    assert cache_service.get("detection", key) == {"score": 0.42}
    stats = cache_service.stats()
    # Other tests share this database; assert on this namespace's hit accounting.
    assert stats["namespaces"]["detection"]["hits"] >= 1
    assert cache_service.get("detection", key) == {"score": 0.42}
    assert cache_service.stats()["namespaces"]["detection"]["hits"] >= 2


def test_cache_prunes_least_recently_used(isolated_cache):
    for index in range(5):
        key = cache_service.make_key({"n": index})
        assert cache_service.set("writing", key, {"n": index})
    stats = cache_service.stats()
    assert stats["namespaces"]["writing"]["entries"] <= 3
    newest = cache_service.make_key({"n": 4})
    assert cache_service.get("writing", newest) == {"n": 4}


def test_cache_key_is_order_insensitive():
    assert cache_service.make_key({"a": 1, "b": [2, 3]}) == cache_service.make_key(
        {"b": [2, 3], "a": 1}
    )


def test_rejects_unsafe_namespace():
    with pytest.raises(ValueError):
        cache_service.get("../escape", "key")


def test_expired_entries_are_dropped(isolated_cache):
    key = cache_service.make_key({"x": 1})
    assert cache_service.set("extraction", key, {"text": "hello"})
    db.execute(
        "UPDATE cache_entries SET created_at = created_at - 7200 WHERE namespace = ?",
        ("extraction",),
    )
    assert cache_service.get("extraction", key) is None
    entries = cache_service.stats()["namespaces"].get("extraction", {}).get("entries", 0)
    assert entries == 0


def test_storage_endpoints(client):
    status = client.get("/api/v1/storage/status")
    assert status.status_code == 200
    body = status.json()
    assert {"database", "cache", "storage"} <= set(body)
    assert body["database"]["journal_mode"].lower() in {"wal", "delete", "memory"}

    optimized = client.post("/api/v1/storage/optimize")
    assert optimized.status_code == 200
    assert optimized.json()["database"]["optimized"] is True

    cleared = client.post("/api/v1/storage/cache/clear")
    assert cleared.status_code == 200
    assert "cleared" in cleared.json()


def test_repeated_detection_is_cached(client, sample_ai_text):
    payload = {"text": sample_ai_text, "include_sentences": True, "include_paragraphs": True}
    first = client.post("/api/v1/detect", json=payload).json()
    second = client.post("/api/v1/detect", json=payload).json()
    assert second["cached"] is True
    assert first["score"] == pytest.approx(second["score"])
    assert second["report_id"] != first["report_id"]


def test_repeated_writing_is_cached(client, sample_ai_text):
    payload = {"text": sample_ai_text, "mode": "standard"}
    first = client.post("/api/v1/write", json=payload).json()
    second = client.post("/api/v1/write", json=payload).json()
    assert second["cached"] is True
    assert second["text"] == first["text"]
    assert len(second["changes"]) == len(first["changes"])
