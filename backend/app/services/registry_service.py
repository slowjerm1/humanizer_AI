"""Local model registry: versions, metrics, rollback and drift.

A "model" here is any artifact the service serves from disk: the detection
classifier, its calibration, the attribution model, or a writing lexicon. The
registry records each version, the metrics it was accepted on, and which
version is currently serving, so a bad release can be rolled back to the
previous one without a redeploy.

Drift is computed from the run traces the observability layer already stores:
the distribution of recent detection scores is compared with the earlier
baseline using the population stability index.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.app.database import db


def _short_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _entry(row: dict) -> dict:
    row = dict(row)
    row["metrics"] = db.decode_json(row.get("metrics"), {}) or {}
    row["is_active"] = bool(row.get("is_active"))
    return row


def register(
    name: str,
    version: str,
    kind: str,
    *,
    path: str | None = None,
    metrics: dict | None = None,
    notes: str = "",
    stage: str = "staging",
    artifact_hash: str | None = None,
    activate: bool = False,
) -> dict:
    """Record a model version, updating the row when it already exists."""
    name = (name or "").strip()
    version = str(version or "").strip()
    if not name or not version:
        raise ValueError("A model name and version are required.")
    with db.connect() as connection:
        existing = connection.execute(
            "SELECT id FROM model_versions WHERE name = ? AND version = ?", (name, version)
        ).fetchone()
        payload = json.dumps(metrics or {})
        if existing:
            record_id = existing[0]
            connection.execute(
                "UPDATE model_versions SET kind = ?, path = ?, metrics = ?, notes = ?,"
                " stage = ?, artifact_hash = COALESCE(?, artifact_hash) WHERE id = ?",
                (kind, path, payload, notes, stage, artifact_hash, record_id),
            )
        else:
            record_id = db.new_id()
            connection.execute(
                "INSERT INTO model_versions (id, name, version, kind, path, metrics, notes,"
                " stage, is_active, artifact_hash, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
                (record_id, name, version, kind, path, payload, notes, stage, artifact_hash, db.utcnow()),
            )
        if activate:
            connection.execute("UPDATE model_versions SET is_active = 0 WHERE name = ?", (name,))
            connection.execute("UPDATE model_versions SET is_active = 1 WHERE id = ?", (record_id,))
        connection.commit()
    return get(name, version)


def get(name: str, version: str) -> dict | None:
    row = db.fetch_one(
        "SELECT * FROM model_versions WHERE name = ? AND version = ?", (name, str(version))
    )
    return _entry(row) if row else None


def active(name: str) -> dict | None:
    row = db.fetch_one(
        "SELECT * FROM model_versions WHERE name = ? AND is_active = 1 ORDER BY created_at DESC",
        (name,),
    )
    return _entry(row) if row else None


def list_versions(name: str | None = None) -> list[dict]:
    if name:
        rows = db.fetch_all(
            "SELECT * FROM model_versions WHERE name = ? ORDER BY created_at DESC", (name,)
        )
    else:
        rows = db.fetch_all("SELECT * FROM model_versions ORDER BY name, created_at DESC")
    return [_entry(row) for row in rows]


def summarise() -> dict:
    """The whole registry grouped by model name, with the serving version."""
    grouped: dict[str, dict] = {}
    for entry in list_versions():
        bucket = grouped.setdefault(entry["name"], {"name": entry["name"], "versions": [], "active_version": None})
        bucket["versions"].append(entry)
        if entry["is_active"]:
            bucket["active_version"] = entry["version"]
    return {"models": list(grouped.values()), "count": len(grouped)}


def activate(name: str, version: str) -> dict:
    """Make a stored version the serving one; returns the entry that was serving."""
    target = get(name, version)
    if target is None:
        raise KeyError(f"No model {name!r} at version {version!r}")
    previous = active(name)
    with db.connect() as connection:
        connection.execute("UPDATE model_versions SET is_active = 0 WHERE name = ?", (name,))
        connection.execute("UPDATE model_versions SET is_active = 1 WHERE id = ?", (target["id"],))
        connection.commit()
    return {
        "activated": {"name": name, "version": str(version)},
        "previous": previous and {"name": previous["name"], "version": previous["version"]},
    }


def rollback(name: str) -> dict:
    """Re-activate the most recent version older than the serving one."""
    current = active(name)
    if current is None:
        raise KeyError(f"No active model named {name!r} to roll back")
    rows = db.fetch_all(
        "SELECT version, created_at FROM model_versions"
        " WHERE name = ? AND version != ? AND created_at < ?"
        " ORDER BY created_at DESC LIMIT 1",
        (name, current["version"], current["created_at"]),
    )
    if not rows:
        raise KeyError(f"No earlier version of {name!r} is available to roll back to")
    return activate(name, rows[0]["version"])


def record_metrics(name: str, version: str, metrics: dict) -> dict:
    """Merge new metrics into a stored version."""
    entry = get(name, version)
    if entry is None:
        raise KeyError(f"No model {name!r} at version {version!r}")
    merged = {**entry["metrics"], **(metrics or {})}
    db.execute(
        "UPDATE model_versions SET metrics = ? WHERE id = ?",
        (json.dumps(merged), entry["id"]),
    )
    return get(name, version)


def ensure_defaults() -> list[dict]:
    """Register the artifacts the service is actually serving.

    The version id is a short hash of the artifact fingerprint, so re-running
    this is idempotent: an unchanged writer or detector keeps its row, and a
    retrained one appears as a new version with the previous version still
    available to roll back to.
    """
    from backend.app.services import model_service

    detector = model_service.get_detector()
    metadata = detector.trained.metadata if detector.trained else None
    registered = []
    for name, kind, fingerprint, metrics in (
        (
            "writer.deterministic",
            "writing_engine",
            model_service.engine_fingerprint(),
            {},
        ),
        (
            "detector.default",
            "detection_classifier",
            model_service.detector_fingerprint(),
            metadata or {},
        ),
    ):
        registered.append(
            register(
                name,
                _short_hash(fingerprint),
                kind,
                metrics=metrics,
                stage="production",
                activate=True,
            )
        )
    return registered


# -- drift ---------------------------------------------------------------

_BINS = 10


def _psi(baseline: list[float], recent: list[float], bins: int = _BINS) -> float:
    """Population stability index between two score distributions."""
    if not baseline or not recent:
        return 0.0
    expected = [0] * bins
    actual = [0] * bins
    for score in baseline:
        expected[min(bins - 1, max(0, int(score * bins)))] += 1
    for score in recent:
        actual[min(bins - 1, max(0, int(score * bins)))] += 1
    total_e, total_a = len(baseline), len(recent)
    psi = 0.0
    for index in range(bins):
        e = max(expected[index] / total_e, 1e-6)
        a = max(actual[index] / total_a, 1e-6)
        psi += (a - e) * math.log(a / e)
    return round(psi, 4)


def detection_drift(window_days: int = 1, baseline_days: int = 30) -> dict:
    """Compare recent detection scores with the earlier baseline.

    The signal is the calibrated AI probability attached to every detection
    trace. A rising index means the scores the service is producing no longer
    look like the ones it produced when the detector was accepted — a prompt to
    re-check calibration before trusting the output.
    """
    rows = db.fetch_all(
        "SELECT created_at, extra FROM run_traces WHERE kind = 'detection' ORDER BY created_at DESC"
    )
    now = datetime.now(timezone.utc)
    recent_cutoff = now - timedelta(days=max(0, window_days))
    baseline_cutoff = now - timedelta(days=max(window_days, baseline_days))
    recent: list[float] = []
    baseline: list[float] = []
    for row in rows:
        value = (db.decode_json(row.get("extra"), {}) or {}).get("ai_probability")
        if not isinstance(value, (int, float)):
            continue
        try:
            created = datetime.fromisoformat(row["created_at"])
        except (TypeError, ValueError):
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        if created >= recent_cutoff:
            recent.append(float(value))
        elif created >= baseline_cutoff:
            baseline.append(float(value))
    if len(recent) < 5 or len(baseline) < 5:
        return {
            "available": False,
            "reason": "Not enough detection traces yet to measure drift.",
            "recent_samples": len(recent),
            "baseline_samples": len(baseline),
        }
    psi = _psi(baseline, recent)
    level = "stable" if psi < 0.1 else "watch" if psi < 0.25 else "drift"
    return {
        "available": True,
        "psi": psi,
        "level": level,
        "recent_samples": len(recent),
        "baseline_samples": len(baseline),
        "recent_mean": round(sum(recent) / len(recent), 4),
        "baseline_mean": round(sum(baseline) / len(baseline), 4),
        "note": (
            "PSI below 0.1 is stable, 0.1-0.25 is a watch level, above 0.25 usually "
            "means the score distribution has shifted and calibration should be rechecked."
        ),
    }
