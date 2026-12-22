"""Measured benchmark metrics for the active detector.

``training/scripts/evaluate_detector.py`` writes ``benchmark.json`` next to the
trained artifacts. This module reads that file and adds the derived rates the
report quotes - accuracy as a percentage and, importantly, the false-positive
rate on the labelled sample - so the UI can show measured numbers instead of an
asserted accuracy constant.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_BENCHMARK_NAME = "benchmark.json"


def _benchmark_path(directory: Path | None = None) -> Path:
    base = Path(directory or os.environ.get("HUMANISEAI_MODEL_DIR", "models"))
    return base / "detection_models" / DEFAULT_BENCHMARK_NAME


def load_benchmark(directory: Path | None = None) -> dict | None:
    """Read the last measured benchmark, or None when it has not been run."""
    path = _benchmark_path(directory)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def benchmark_summary(directory: Path | None = None) -> dict | None:
    """The benchmark with derived percentages, or None when unavailable."""
    raw = load_benchmark(directory)
    if not raw:
        return None
    confusion = raw.get("confusion_matrix") or {}
    fp = float(confusion.get("fp", 0))
    tn = float(confusion.get("tn", 0))
    fn = float(confusion.get("fn", 0))
    tp = float(confusion.get("tp", 0))
    negative = fp + tn
    positive = tp + fn
    return {
        **raw,
        "accuracy_percent": round(float(raw.get("accuracy", 0.0)) * 100, 1),
        "false_positive_rate": round(fp / negative, 4) if negative else None,
        "false_negative_rate": round(fn / positive, 4) if positive else None,
        "measured": True,
    }
