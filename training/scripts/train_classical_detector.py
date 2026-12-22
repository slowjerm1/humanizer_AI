#!/usr/bin/env python3
"""Train the calibrated three-class classical detector on openly licensed corpora.

This is the CPU-feasible detector a report can quote honestly: interpretable
style features plus the most common words and word pairs, a class-balanced
logistic regression over human / mixed / AI text, and cut-offs fitted on a
held-out validation slice. No GPU or transformer is needed.

Corpora (all openly licensed, fetched from the Hugging Face Hub):

* ``scihra``      ``mithu-ngl/SciHRA-Detect`` (Apache-2.0) - science abstracts:
                  human (``hgt``), AI-revised (``art``) and AI-written (``agt``).
* ``beemo``       ``toloka/beemo`` (MIT) - answers: human, model and expert-edited.
* ``cheat``       ``acmc/cheat`` (MIT) - IEEE abstracts: human and ChatGPT.
* ``ghostbuster`` ``acmc/ghostbuster_essay`` (CC BY 3.0) - essays: human, machine.

Rows are split by source paper or prompt so a human text and its AI versions
never straddle the train/test boundary. The human/mixed/ai cut-offs are fitted
on a validation slice, and a measured ``benchmark.json`` is written for the API
and UI.

Example:

    python training/scripts/train_classical_detector.py \\
        --datasets scihra,beemo,cheat,ghostbuster --max-per-class 1500

Validate the pipeline without the network:

    python training/scripts/train_classical_detector.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from detection_engine.calibration import write_calibration  # noqa: E402
from detection_engine.classifier import (  # noqa: E402
    AI,
    DEFAULT_CUTOFFS,
    HUMAN,
    MIXED,
    fit_classifier,
    save_detector,
)
from detection_engine.vectorizers import build_feature_union  # noqa: E402

DETECTION_DIR = Path(os.environ.get("HUMANISEAI_MODEL_DIR", "models")) / "detection_models"
DEFAULT_BENCHMARK = DETECTION_DIR / "benchmark.json"
DATASET_CHOICES = ("scihra", "beemo", "cheat", "ghostbuster")


# -- dataset loaders ---------------------------------------------------------
# Each loader yields ``{"text", "label", "group", "source"}`` rows. ``group`` is
# the source paper or prompt, so the split keeps a human text and its AI
# versions together. ``per_class`` caps each class to keep a bounded read.


def _row(text: str, label: str, group: str | None, source: str) -> dict:
    return {"text": text, "label": label, "group": group, "source": source}


def _keep(counts: dict[str, int], label: str, per_class: int | None) -> bool:
    return per_class is None or counts.get(label, 0) < per_class


def _saturated(counts: dict[str, int], labels: tuple[str, ...], per_class: int | None) -> bool:
    return bool(per_class) and all(counts.get(label, 0) >= per_class for label in labels)


def _load_scihra(per_class: int | None, streaming: bool = True) -> list[dict]:
    from datasets import load_dataset

    data = load_dataset("mithu-ngl/SciHRA-Detect", split="train", streaming=streaming)
    fields = (("hgt", HUMAN), ("art", MIXED), ("agt", AI))
    rows: list[dict] = []
    counts: dict[str, int] = {}
    for record in data:
        group = str(record.get("article_id") or record.get("source") or "scihra")
        for field, label in fields:
            text = (record.get(field) or "").strip()
            if text and _keep(counts, label, per_class):
                rows.append(_row(text, label, group, "scihra"))
                counts[label] = counts.get(label, 0) + 1
        if _saturated(counts, (HUMAN, MIXED, AI), per_class):
            break
    return rows


def _load_beemo(per_class: int | None, streaming: bool = True) -> list[dict]:
    from datasets import load_dataset

    data = load_dataset("toloka/beemo", split="train", streaming=streaming)
    fields = (("human_output", HUMAN), ("human_edits", MIXED), ("model_output", AI))
    rows: list[dict] = []
    counts: dict[str, int] = {}
    for record in data:
        group = str(record.get("prompt_id") or "beemo")
        for field, label in fields:
            value = record.get(field)
            text = value.strip() if isinstance(value, str) else ""
            if text and _keep(counts, label, per_class):
                rows.append(_row(text, label, group, "beemo"))
                counts[label] = counts.get(label, 0) + 1
        if _saturated(counts, (HUMAN, MIXED, AI), per_class):
            break
    return rows


def _load_cheat(per_class: int | None, streaming: bool = True) -> list[dict]:
    from datasets import load_dataset

    data = load_dataset("acmc/cheat", split="train", streaming=streaming)
    rows: list[dict] = []
    counts: dict[str, int] = {}
    for record in data:
        text = (record.get("text") or "").strip()
        if not text:
            continue
        model = str(record.get("model") or "").lower()
        if not record.get("generated"):
            label = HUMAN
        elif any(token in model for token in ("edit", "paraphras", "revis")):
            label = MIXED
        else:
            label = AI
        if _keep(counts, label, per_class):
            group = str(record.get("title") or record.get("id") or "cheat")
            rows.append(_row(text, label, group, "cheat"))
            counts[label] = counts.get(label, 0) + 1
        if _saturated(counts, (HUMAN, AI), per_class):
            break
    return rows


def _load_ghostbuster(per_class: int | None, streaming: bool = True) -> list[dict]:
    from datasets import load_dataset

    data = load_dataset("acmc/ghostbuster_essay", split="train", streaming=streaming)
    rows: list[dict] = []
    counts: dict[str, int] = {}
    for record in data:
        text = (record.get("text") or "").strip()
        if not text:
            continue
        label = AI if record.get("generated") else HUMAN
        if _keep(counts, label, per_class):
            rows.append(_row(text, label, None, "ghostbuster"))
            counts[label] = counts.get(label, 0) + 1
        if _saturated(counts, (HUMAN, AI), per_class):
            break
    return rows


LOADERS = {
    "scihra": _load_scihra,
    "beemo": _load_beemo,
    "cheat": _load_cheat,
    "ghostbuster": _load_ghostbuster,
}


# -- splitting and metrics ---------------------------------------------------


def _split(rows: list[dict], test_size: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Group-disjoint split so a paper/prompt never appears on both sides."""
    from sklearn.model_selection import GroupShuffleSplit

    groups = [row["group"] or f"row-{index}" for index, row in enumerate(rows)]
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_index, test_index = next(splitter.split(rows, groups=groups))
    return [rows[i] for i in train_index], [rows[i] for i in test_index]


def _ai_likeness(model, features) -> list[float]:
    """The 0-100 scalar: full weight for AI, half weight for mixed."""
    probabilities = model.predict_proba(features)
    classes = [str(name) for name in model.classes_]
    ai_index = classes.index(AI) if AI in classes else None
    mixed_index = classes.index(MIXED) if MIXED in classes else None
    scores: list[float] = []
    for row in probabilities:
        value = 0.0
        if ai_index is not None:
            value += float(row[ai_index])
        if mixed_index is not None:
            value += 0.5 * float(row[mixed_index])
        scores.append(min(1.0, value) * 100.0)
    return scores


def _best_threshold(scores: list[float], positives: list[bool]) -> float:
    """Youden's J: the score cut-off that best separates the positives."""
    pairs = sorted(zip(scores, positives, strict=False), key=lambda item: item[0], reverse=True)
    total_positive = sum(1 for _, flag in pairs if flag)
    total_negative = len(pairs) - total_positive
    if not total_positive or not total_negative:
        return DEFAULT_CUTOFFS["ai"]
    true_positive = false_positive = 0
    best_threshold, best_j = pairs[0][0], -1.0
    for index, (score, flag) in enumerate(pairs):
        if flag:
            true_positive += 1
        else:
            false_positive += 1
        if index + 1 < len(pairs) and pairs[index + 1][0] == score:
            continue
        tpr = true_positive / total_positive
        fpr = false_positive / total_negative
        if tpr - fpr > best_j:
            best_j, best_threshold = tpr - fpr, score
    return round(float(best_threshold), 1)


def _confusion(truth: list[int], predicted: list[int]) -> dict[str, int]:
    pairs = list(zip(truth, predicted, strict=False))
    tp = sum(1 for a, b in pairs if a == 1 and b == 1)
    tn = sum(1 for a, b in pairs if a == 0 and b == 0)
    fp = sum(1 for a, b in pairs if a == 0 and b == 1)
    fn = sum(1 for a, b in pairs if a == 1 and b == 0)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _class_counts(labels: list[str]) -> dict[str, int]:
    return {name: labels.count(name) for name in (HUMAN, MIXED, AI) if labels.count(name)}


# -- orchestration -----------------------------------------------------------


def _collect(datasets: list[str], per_class: int | None, streaming: bool) -> list[dict]:
    rows: list[dict] = []
    for name in datasets:
        loader = LOADERS[name]
        try:
            loaded = loader(per_class, streaming)
        except Exception as exc:  # noqa: BLE001 - a missing corpus must not abort the run
            print(f"  ! {name}: {type(exc).__name__}: {exc}")
            continue
        print(f"  {name}: {len(loaded)} rows")
        rows.extend(loaded)
    return rows


def _fit_cutoffs(validation_scores: list[float], validation_labels: list[str]) -> dict[str, float]:
    mixed = _best_threshold(
        validation_scores, [label != HUMAN for label in validation_labels]
    )
    ai = _best_threshold(validation_scores, [label == AI for label in validation_labels])
    if ai <= mixed:
        ai = min(100.0, max(mixed + 10.0, mixed))
    return {"mixed": mixed, "ai": round(float(ai), 1)}


def _evaluate(model, vectorizer, rows: list[dict], cutoffs: dict[str, float]) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    features = vectorizer.transform([row["text"] for row in rows])
    labels = [row["label"] for row in rows]
    predictions = list(model.predict(features))
    report = classification_report(labels, predictions, output_dict=True, zero_division=0) if len(set(labels)) > 1 else {}
    per_class = {
        name: {
            "precision": round(float(report[name]["precision"]), 4),
            "recall": round(float(report[name]["recall"]), 4),
            "f1": round(float(report[name]["f1-score"]), 4),
            "support": int(report[name]["support"]),
        }
        for name in (HUMAN, MIXED, AI)
        if name in report
    }
    three_class = {
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "f1_macro": round(float(f1_score(labels, predictions, average="macro", zero_division=0)), 4),
        "per_class": per_class,
    }
    # Binary human-vs-AI view at the AI cut-off; "mixed" rows are excluded so the
    # false-positive rate is measured on genuinely human text only.
    scores = _ai_likeness(model, features)
    binary = [
        (score, label) for score, label in zip(scores, labels, strict=False) if label in (HUMAN, AI)
    ]
    confusion = _confusion(
        [1 if label == AI else 0 for _, label in binary],
        [1 if score >= cutoffs["ai"] else 0 for score, _ in binary],
    )
    total = sum(confusion.values()) or 1
    negative = confusion["fp"] + confusion["tn"]
    return {
        "three_class": three_class,
        "confusion_matrix": confusion,
        "accuracy": round((confusion["tp"] + confusion["tn"]) / total, 4),
        "false_positive_rate": round(confusion["fp"] / negative, 4) if negative else None,
        "samples": _class_counts(labels),
    }


def _register(directory: Path) -> bool:
    """Best-effort: record the served detector in the local model registry.

    Reuses the same content-hashed registration the app performs at startup,
    so a retrained detector appears as a new version and the previous one stays
    available to roll back to. Skipped when the artifacts were written outside
    the directory the service actually serves from.
    """
    try:
        from backend.app.core.config import settings

        served = (settings.model_dir / "detection_models").resolve()
        if Path(directory).resolve() != served:
            print(f"  registry skipped: {directory} is not the served directory ({served})")
            return False
        from backend.app.database import db

        db.init_db()
        from backend.app.services import registry_service

        entries = registry_service.ensure_defaults()
        if entries:
            active = entries[-1]
            print(f"  registered {active.get('name')} @ {active.get('version')}")
        return bool(entries)
    except Exception as exc:  # noqa: BLE001 - registry is optional tooling
        print(f"  registry update skipped: {type(exc).__name__}: {exc}")
        return False


def _dry_run_rows() -> list[dict]:
    human = [
        "We measured the sample twice and the readings still disagreed, so we ran it again.",
        "I think the second batch looked better, though honestly I'm not sure why.",
        "The old machine broke on a Tuesday, which annoyed everyone in the lab.",
    ] * 12
    mixed = [
        "The results demonstrate a notable improvement, suggesting the revised approach is beneficial.",
        "Our findings indicate that the updated method yields improved outcomes overall.",
        "The data reveal a consistent pattern, and the revised analysis supports this view.",
    ] * 12
    ai = [
        "It is important to note that the framework plays a crucial role in the evolving landscape.",
        "Furthermore, the implementation demonstrates a comprehensive approach to preprocessing.",
        "Moreover, the results indicate that the proposed methodology is highly effective.",
    ] * 12
    rows: list[dict] = []
    for index, text in enumerate(human):
        rows.append(_row(text, HUMAN, f"g{index}", "dry"))
    for index, text in enumerate(mixed):
        rows.append(_row(text, MIXED, f"g{200 + index}", "dry"))
    for index, text in enumerate(ai):
        rows.append(_row(text, AI, f"g{400 + index}", "dry"))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=",".join(DATASET_CHOICES),
                        help="comma-separated subset of: " + ", ".join(DATASET_CHOICES))
    parser.add_argument("--max-per-class", type=int, default=1500)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--ngram-max-features", type=int, default=20_000)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DETECTION_DIR)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="offline check: synthetic rows, no network, nothing persisted")
    args = parser.parse_args()

    if args.dry_run:
        args.datasets = "dry"
        args.min_df = 1
        args.no_save = True
        args.no_register = True

    if args.dry_run:
        rows = _dry_run_rows()
    else:
        selected = [name.strip() for name in args.datasets.split(",") if name.strip()]
        unknown = [name for name in selected if name not in LOADERS]
        if unknown:
            print(f"Unknown datasets: {', '.join(unknown)}")
            return 1
        print("Loading corpora ...")
        rows = _collect(selected, args.max_per_class, streaming=True)

    labels = {row["label"] for row in rows}
    if len(rows) < 60 or len(labels) < 2:
        print(f"Not enough data to train ({len(rows)} rows, classes {sorted(labels)}).")
        return 1
    print(f"Collected {len(rows)} rows: {_class_counts([row['label'] for row in rows])}")

    train_pool, test_rows = _split(rows, args.test_size, args.seed)
    train_rows, val_rows = _split(train_pool, args.val_size, args.seed)
    if len(set(row["label"] for row in train_rows)) < 2 or not val_rows:
        print("Split left a side without enough classes; reduce --max-per-class.")
        return 1

    vectorizer = build_feature_union(
        ngram_max_features=args.ngram_max_features, min_df=args.min_df
    )
    train_features = vectorizer.fit_transform([row["text"] for row in train_rows])
    model, calibration_info = fit_classifier(
        train_features, [row["label"] for row in train_rows], args.seed, True
    )
    print(f"  features: {train_features.shape[1]} (style + 1-2 grams); calibration: {calibration_info}")

    val_scores = _ai_likeness(model, vectorizer.transform([row["text"] for row in val_rows]))
    val_labels = [row["label"] for row in val_rows]
    cutoffs = _fit_cutoffs(val_scores, val_labels)
    print(f"  cut-offs (validation): mixed>={cutoffs['mixed']} ai>={cutoffs['ai']}")

    evaluation = _evaluate(model, vectorizer, test_rows, cutoffs)
    benchmark = {
        "dataset": "+".join(sorted({row["source"] for row in rows})) if not args.dry_run else "dry-run",
        "samples": {"total": len(test_rows), **evaluation["samples"]},
        "model": "logistic_regression (style + 1-2 gram)",
        "algorithm": "calibrated_three_class_logistic_regression",
        "cutoffs": cutoffs,
        "threshold": round(cutoffs["ai"] / 100.0, 4),
        "accuracy": evaluation["accuracy"],
        "false_positive_rate": evaluation["false_positive_rate"],
        "confusion_matrix": evaluation["confusion_matrix"],
        "three_class": evaluation["three_class"],
        "validation": {"examples": len(val_rows), "cutoffs": cutoffs},
        "sources": _class_counts([row["source"] for row in rows]),
        "note": (
            "Measured on a group-disjoint held-out split (a paper/prompt never "
            "appears in both train and test). Validate on an independent, "
            "representative corpus before quoting accuracy publicly."
        ),
    }
    print(json.dumps(benchmark, indent=2))

    if args.no_save:
        print("\n--dry-run: nothing persisted.")
        return 0

    metadata = {
        "name": "HAI-DX",
        "version": "0.2-classical",
        "algorithm": "logistic_regression",
        "features": "style + word/word-pair n-grams",
        "classes": sorted(labels),
        "cutoffs": cutoffs,
        "feature_count": int(train_features.shape[1]),
        "ngram_max_features": args.ngram_max_features,
        "calibration": calibration_info,
        "metrics": evaluation["three_class"],
        "benchmark": benchmark,
        "seed": args.seed,
        "note": "Trained on openly licensed corpora; validate externally before quoting accuracy.",
    }
    save_detector(args.output_dir, vectorizer, model, metadata)
    write_calibration(
        cutoffs["mixed"],
        cutoffs["ai"],
        scores=val_scores,
        labels=[1 if label == AI else 0 for label in val_labels],
        metrics={"examples": len(val_labels), "cutoffs": cutoffs, "source": "train_classical_detector"},
        output_dir=args.output_dir,
    )
    args.benchmark.parent.mkdir(parents=True, exist_ok=True)
    args.benchmark.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    print(f"\nSaved detector to {args.output_dir}")
    print(f"Saved measured benchmark to {args.benchmark}")

    if not args.no_register:
        _register(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
