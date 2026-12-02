#!/usr/bin/env python3
"""Evaluate the active detector on a labelled CSV without retraining."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from detection_engine.service import DetectionService


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    args = parser.parse_args()
    service = DetectionService()
    rows = []
    with args.csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            text = (row.get(args.text_column) or "").strip()
            label = (row.get(args.label_column) or "").strip().lower()
            if text and label:
                rows.append((text, 1 if label in {"1", "ai", "ai-generated", "machine"} else 0))
    predictions = []
    for text, label in rows:
        score = service.score(text)
        predictions.append({"label": label, "score": score, "predicted": int(score >= 70)})
    tp = sum(1 for p in predictions if p["label"] == 1 and p["predicted"] == 1)
    tn = sum(1 for p in predictions if p["label"] == 0 and p["predicted"] == 0)
    fp = sum(1 for p in predictions if p["label"] == 0 and p["predicted"] == 1)
    fn = sum(1 for p in predictions if p["label"] == 1 and p["predicted"] == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    report = {
        "model_version": service.model_version,
        "examples": len(predictions),
        "threshold": 70,
        "accuracy": round((tp + tn) / len(predictions), 4) if predictions else 0.0,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "note": "External validation is required before making accuracy claims.",
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())