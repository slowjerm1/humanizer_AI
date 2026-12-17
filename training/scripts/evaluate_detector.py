#!/usr/bin/env python3
"""Evaluate the active detector on a labelled CSV without retraining.

Produces honest, measured numbers - ROC-AUC, Brier score, accuracy/precision/
recall/F1 and a reliability table - and, unless ``--no-save`` is passed, writes
them to ``models/detection_models/benchmark.json`` so the API and UI can quote
the *measured* performance instead of an asserted constant.

The AUC and Brier are computed with plain Python so this script has no hard
scikit-learn dependency; if the detector is calibrated, the calibrated
probability is scored, otherwise the raw score/100 is used.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from detection_engine.service import DetectionService

DEFAULT_OUTPUT = Path("models/detection_models/benchmark.json")


def _roc_auc(labels: list[int], probs: list[float]) -> float | None:
    positives = [p for p, label in zip(probs, labels) if label == 1]
    negatives = [p for p, label in zip(probs, labels) if label == 0]
    if not positives or not negatives:
        return None
    wins = 0.0
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def _brier(labels: list[int], probs: list[float]) -> float:
    return sum((p - label) ** 2 for p, label in zip(probs, labels)) / len(labels)


def _reliability(labels: list[int], probs: list[float], bins: int = 10) -> list[dict]:
    table: list[dict] = []
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        bucket = [
            (p, label)
            for p, label in zip(probs, labels)
            # Last bin is inclusive of 1.0.
            if (low <= p < high) or (index == bins - 1 and p == 1.0)
        ]
        if not bucket:
            continue
        table.append(
            {
                "bin": f"{low:.1f}-{high:.1f}",
                "count": len(bucket),
                "mean_predicted": round(sum(p for p, _ in bucket) / len(bucket), 4),
                "observed_ai": round(sum(label for _, label in bucket) / len(bucket), 4),
            }
        )
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--threshold", type=float, default=0.5, help="probability cut-off")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-save", action="store_true", help="print only, do not persist")
    args = parser.parse_args()

    service = DetectionService()
    calibration = service.calibration

    def ai_probability(score: float) -> float:
        if calibration:
            return float(calibration.probability(score))
        return max(0.0, min(1.0, score / 100.0))

    labels: list[int] = []
    probs: list[float] = []
    rows: list[dict] = []
    with args.csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            text = (row.get(args.text_column) or "").strip()
            label = (row.get(args.label_column) or "").strip().lower()
            if not text or not label:
                continue
            is_ai = 1 if label in {"1", "ai", "ai-generated", "ai_generated", "machine", "mgt"} else 0
            score = service.score(text)
            prob = ai_probability(score)
            labels.append(is_ai)
            probs.append(prob)
            rows.append({"label": is_ai, "score": score, "probability": round(prob, 4)})

    if not rows:
        print("No usable labelled rows found.")
        return 1

    predicted = [1 if p >= args.threshold else 0 for p in probs]
    tp = sum(1 for a, b in zip(labels, predicted) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(labels, predicted) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(labels, predicted) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(labels, predicted) if a == 1 and b == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = _roc_auc(labels, probs)

    report = {
        "model_version": service.model_version,
        "calibration_active": calibration is not None,
        "examples": len(rows),
        "ai_examples": sum(labels),
        "human_examples": len(labels) - sum(labels),
        "threshold": args.threshold,
        "accuracy": round((tp + tn) / len(rows), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": None if auc is None else round(auc, 4),
        "brier": round(_brier(labels, probs), 4),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "reliability": _reliability(labels, probs),
        "note": (
            "Measured on this labelled sample only. Validate on an independent, "
            "representative corpus before quoting accuracy."
        ),
    }
    print(json.dumps(report, indent=2))

    if not args.no_save:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved measured metrics to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
