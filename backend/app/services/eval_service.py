"""Offline, repeatable quality-eval harness for the writing engine.

The harness runs a small, curated, labelled suite of texts through the
deterministic writing engine and reports *measured* numbers: determinism,
meaning-preservation errors, quality-check outcomes, readability and phrasing
deltas, and the observed detector-score shift.

Two honesty constraints shape the design:

* Detector scores are reported descriptively. They are **not** an objective:
  this project optimises for natural, clear writing, not for evading a
  classifier. The pass/fail gates therefore test determinism, preservation and
  quality - never detector evasion.
* The suite is small and curated, so its numbers characterise *this engine on
  these samples*, not general performance. Every response says so.

The run is side-effect free: it calls the engine and detector directly and does
not touch the writing/detection session history or cache.
"""

from __future__ import annotations

import difflib
import time
from typing import Any

from ai_engine.config import WritingConfig, WritingMode
from ai_engine.evaluation import text_metrics
from ai_engine.quality import quality_check
from ai_engine.textutils import words
from backend.app.database import db
from backend.app.services import observability_service
from backend.app.services.model_service import get_detector, get_engine

DEFAULT_MODES = ("human_written", "academic", "paraphrase")

_WARMUP_TEXT = (
    "It is important to note that this short sentence warms the optional "
    "language models before the timed suite begins."
)

# A small, curated, labelled suite. "ai" samples lean on the formulaic phrasing
# this engine targets; "human" samples vary rhythm and carry concrete detail,
# citations and numbers so preservation checks have something to assert.
SUITE: tuple[dict[str, Any], ...] = (
    {
        "id": "ai_academic",
        "label": "ai",
        "tags": ["academic", "formulaic"],
        "text": (
            "It is important to note that artificial intelligence has revolutionized "
            "the landscape of modern education. Moreover, educators leverage data-driven "
            "insights to improve outcomes. Furthermore, personalized learning pathways "
            "empower students to delve into complex topics. In conclusion, AI plays a "
            "pivotal role in shaping the future of learning."
        ),
    },
    {
        "id": "ai_business",
        "label": "ai",
        "tags": ["business", "formulaic"],
        "text": (
            "In today's fast-paced business environment, organizations must leverage "
            "robust and seamless solutions to navigate an ever-evolving landscape. "
            "It is crucial to foster a culture of innovation that underscores the "
            "importance of collaboration. By embracing cutting-edge technologies, "
            "companies can unlock unprecedented opportunities and drive sustainable growth."
        ),
    },
    {
        "id": "ai_technology",
        "label": "ai",
        "tags": ["technology", "formulaic"],
        "text": (
            "Cloud computing has fundamentally transformed the way businesses operate. "
            "It is important to note that scalability and flexibility are essential "
            "considerations. Moreover, organizations can seamlessly integrate a myriad "
            "of services. In conclusion, the cloud represents a pivotal shift in modern "
            "infrastructure."
        ),
    },
    {
        "id": "ai_health",
        "label": "ai",
        "tags": ["health", "formulaic"],
        "text": (
            "Regular exercise plays a crucial role in maintaining overall well-being. "
            "It is important to note that physical activity can significantly reduce the "
            "risk of chronic disease. Moreover, a balanced diet underscores the importance "
            "of proper nutrition. In conclusion, a holistic approach is essential for "
            "optimal health."
        ),
    },
    {
        "id": "human_personal",
        "label": "human",
        "tags": ["personal", "narrative"],
        "text": (
            "I started running last March, mostly because my brother wouldn't stop "
            "nagging me about it. Three miles felt impossible at first. Now I do five "
            "before work, and honestly, the hard part is just getting out the door. "
            "My knees complain, but they always have."
        ),
    },
    {
        "id": "human_academic",
        "label": "human",
        "tags": ["academic", "citations"],
        "text": (
            "The 2019 pilot ran for eleven weeks across four schools in Leeds. "
            "Attendance rose by 8%, though the authors (Smith et al., 2020) caution "
            "that the sample was too small to generalise. I remain sceptical of the "
            "headline claim."
        ),
    },
    {
        "id": "human_technology",
        "label": "human",
        "tags": ["technology", "narrative"],
        "text": (
            "The bug turned out to be a race condition in the retry loop. We'd assumed "
            "the queue was single-threaded; it wasn't. Two hours of staring at logs "
            "later, we added a mutex and the crashes stopped. Simple fix, embarrassing cause."
        ),
    },
    {
        "id": "human_narrative",
        "label": "human",
        "tags": ["personal", "narrative"],
        "text": (
            "My grandmother kept every receipt in a shoebox under her bed. I never "
            "understood why until she died, and we found the dates pencilled on the back "
            "of each one. Groceries, bus fare, a birthday card. She was keeping a diary "
            "nobody was supposed to read."
        ),
    },
)


def _roc_auc(labels: list[int], scores: list[float]) -> float | None:
    """Mann-Whitney AUC, dependency-free. None when a class is absent."""
    positives = [s for s, label in zip(scores, labels) if label == 1]
    negatives = [s for s, label in zip(scores, labels) if label == 0]
    if not positives or not negatives:
        return None
    wins = 0.0
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(positives) * len(negatives)), 4)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = fraction * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return round(ordered[low] * (1 - weight) + ordered[high] * weight, 2)


def _change_rate(before: str, after: str) -> float:
    """Character-level change rate in [0, 1]; 0 means unchanged."""
    if not before:
        return 0.0
    similarity = difflib.SequenceMatcher(None, before, after).ratio()
    return round(1.0 - similarity, 4)


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _resolve_modes(modes: list[str] | None) -> list[WritingMode]:
    requested = modes or list(DEFAULT_MODES)
    resolved: list[WritingMode] = []
    for name in requested:
        try:
            resolved.append(WritingMode(name))
        except ValueError as exc:
            raise ValueError(f"Unknown writing mode: {name}") from exc
    return resolved


def run_suite(
    modes: list[str] | None = None,
    *,
    include_detector: bool = True,
) -> dict:
    """Run the labelled suite across modes and return measured metrics."""
    selected = _resolve_modes(modes)
    engine = get_engine()
    detector = get_detector() if include_detector else None

    # Warm-up: the first call lazily loads optional corpora (WordNet, spaCy) and
    # the detector. Measure it separately so the latency figures below describe
    # steady-state behaviour rather than a one-off cold start.
    warmup_started = time.perf_counter()
    engine.process(_WARMUP_TEXT, WritingConfig())
    if detector is not None:
        detector.score(_WARMUP_TEXT)
    warmup_ms = round((time.perf_counter() - warmup_started) * 1000, 2)

    started = time.perf_counter()

    latencies: list[float] = []
    detector_before: list[float] = []
    detector_labels: list[int] = []
    mode_stats: dict[str, dict[str, Any]] = {
        mode.value: {
            "quality": {"pass": 0, "review": 0, "fail": 0},
            "preservation_errors": 0,
            "deterministic_runs": 0,
            "runs": 0,
            "changes": [],
            "change_rates": [],
            "readability_delta": [],
            "ai_phrase_density_delta": [],
            "detector_before": [],
            "detector_after": [],
        }
        for mode in selected
    }

    for sample in SUITE:
        text = sample["text"]
        original_metrics = text_metrics(text)
        if detector is not None:
            detector_before.append(detector.score(text))
            detector_labels.append(1 if sample["label"] == "ai" else 0)

        for mode in selected:
            stats = mode_stats[mode.value]
            config = WritingConfig(mode=mode)
            run_started = time.perf_counter()
            result = engine.process(text, config)
            latencies.append(round((time.perf_counter() - run_started) * 1000, 2))

            # Determinism: the engine is seeded, so an identical config must
            # reproduce byte-identical output.
            replay = engine.process(text, WritingConfig(mode=mode))
            stats["runs"] += 1
            if replay.text == result.text:
                stats["deterministic_runs"] += 1

            revised_metrics = text_metrics(result.text)
            quality = quality_check(text, result.text)
            status = quality["summary"]["status"]
            stats["quality"][status] = stats["quality"].get(status, 0) + 1
            stats["preservation_errors"] += quality["summary"]["errors"]

            stats["changes"].append(len(result.changes))
            stats["change_rates"].append(_change_rate(text, result.text))
            stats["readability_delta"].append(
                round(revised_metrics["flesch_reading_ease"] - original_metrics["flesch_reading_ease"], 2)
            )
            stats["ai_phrase_density_delta"].append(
                round(revised_metrics["ai_phrase_density"] - original_metrics["ai_phrase_density"], 3)
            )
            if detector is not None:
                stats["detector_before"].append(detector.score(text))
                stats["detector_after"].append(detector.score(result.text))

    total_latency = round((time.perf_counter() - started) * 1000, 2)

    modes_report: dict[str, dict[str, Any]] = {}
    determinism_ok = True
    preservation_ok = True
    quality_ok = True
    for mode in selected:
        stats = mode_stats[mode.value]
        runs = stats["runs"] or 1
        determinism_rate = round(stats["deterministic_runs"] / runs, 4)
        determinism_ok = determinism_ok and determinism_rate == 1.0
        preservation_ok = preservation_ok and stats["preservation_errors"] == 0
        quality_ok = quality_ok and stats["quality"].get("fail", 0) == 0
        detector_block = None
        if detector is not None and stats["detector_before"]:
            before_mean = _mean(stats["detector_before"])
            after_mean = _mean(stats["detector_after"])
            detector_block = {
                "mean_before": before_mean,
                "mean_after": after_mean,
                "mean_delta": round((after_mean or 0.0) - (before_mean or 0.0), 2),
            }
        modes_report[mode.value] = {
            "runs": stats["runs"],
            "quality": stats["quality"],
            "quality_pass_rate": round(stats["quality"].get("pass", 0) / runs, 4),
            "preservation_errors": stats["preservation_errors"],
            "determinism_rate": determinism_rate,
            "avg_changes": _mean([float(value) for value in stats["changes"]]),
            "avg_change_rate": _mean(stats["change_rates"]),
            "readability_delta": _mean(stats["readability_delta"]),
            "ai_phrase_density_delta": _mean(stats["ai_phrase_density_delta"]),
            "detector": detector_block,
        }

    separation = None
    if detector is not None and detector_before:
        ai_scores = [s for s, label in zip(detector_before, detector_labels) if label == 1]
        human_scores = [s for s, label in zip(detector_before, detector_labels) if label == 0]
        separation = {
            "roc_auc": _roc_auc(detector_labels, detector_before),
            "ai_mean": _mean(ai_scores),
            "human_mean": _mean(human_scores),
            "note": (
                "Separation of the detector on the original labelled samples. "
                "Reported for transparency only; it is not a target of the humaniser."
            ),
        }

    gates = [
        {
            "name": "determinism",
            "ok": determinism_ok,
            "detail": "Every run reproduces byte-identical output for the same config.",
        },
        {
            "name": "meaning_preservation",
            "ok": preservation_ok,
            "detail": "No citation, numeric, entity or terminology loss across the suite.",
        },
        {
            "name": "quality_no_failures",
            "ok": quality_ok,
            "detail": "No sample produced a failing quality report.",
        },
    ]
    grade = "pass" if all(gate["ok"] for gate in gates) else "review"

    report = {
        "generated_at": db.utcnow(),
        "suite": {
            "samples": len(SUITE),
            "ai": sum(1 for s in SUITE if s["label"] == "ai"),
            "human": sum(1 for s in SUITE if s["label"] == "human"),
            "modes": [mode.value for mode in selected],
        },
        "modes": modes_report,
        "detector_separation": separation,
        "latency_ms": {
            "p50": _percentile(latencies, 0.5),
            "p95": _percentile(latencies, 0.95),
            "max": round(max(latencies), 2) if latencies else None,
            "total": total_latency,
            "warmup": warmup_ms,
        },
        "gates": gates,
        "grade": grade,
        "notes": [
            "Measured on a small curated suite; results characterise this engine on "
            "these samples, not general writing quality.",
            "Detector scores are descriptive. The humaniser targets natural, clear "
            "writing, not classifier evasion.",
            "The run is deterministic and side-effect free: no sessions or cache entries "
            "are written.",
        ],
    }
    observability_service.record_run(
        "eval",
        status="ok" if grade == "pass" else "review",
        engine="HumaniseAI Deterministic Writer",
        duration_ms=total_latency,
        extra={
            "grade": grade,
            "modes": [mode.value for mode in selected],
            "latency_p95_ms": report["latency_ms"]["p95"],
            "gates": {gate["name"]: gate["ok"] for gate in gates},
        },
    )
    return report


def list_samples() -> dict:
    """Describe the built-in suite without running the engine."""
    return {
        "count": len(SUITE),
        "samples": [
            {
                "id": sample["id"],
                "label": sample["label"],
                "tags": sample["tags"],
                "word_count": len(words(sample["text"])),
            }
            for sample in SUITE
        ],
    }
