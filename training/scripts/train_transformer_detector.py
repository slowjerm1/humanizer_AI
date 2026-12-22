#!/usr/bin/env python3
"""Fine-tune a transformer AI-text detector on public labelled corpora.

This is the accuracy lever. The built-in heuristic measures surface stylometry;
a sequence-classification transformer trained on labelled human/AI text learns
token-level cues that surface features miss, which is what lifts detection on
fluent, newest-model output.

Data comes from the Hugging Face Hub (needs the ``datasets`` extra and network
on first run). Four schemas are wired in:

* ``mage``            - ``yaful/MAGE`` (text + int label; the benchmark the
                        competitor cites is a MAGE variant)
* ``hc3``             - ``Hello-SimpleAI/HC3`` (human vs ChatGPT answers)
* ``gpt-wiki-intro``  - ``aadityaubator/gpt-wiki-intro`` (wiki vs generated)
* ``raid``            - ``liamdugan/raid`` (adversarial, multi-model)

The script always writes an honest confusion matrix and, unless ``--no-save``
is passed, ``models/detection_models/benchmark.json`` so the API and UI quote
*measured* accuracy and false-positive rates instead of an asserted constant.

Example (CPU-friendly pilot):

    python training/scripts/train_transformer_detector.py \
        --dataset mage --max-per-class 2000 --epochs 1

Validate the whole pipeline in seconds without a full run:

    python training/scripts/train_transformer_detector.py --dataset mage --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os  # noqa: E402

from detection_engine.transformer_detector import default_model_dir  # noqa: E402

DEFAULT_OUTPUT = default_model_dir()
DEFAULT_BENCHMARK = Path(
    os.environ.get("HUMANISEAI_MODEL_DIR", "models")
) / "detection_models" / "benchmark.json"

DATASETS = ("mage", "hc3", "gpt-wiki-intro", "raid")


# -- dataset loaders ---------------------------------------------------------
# Each loader yields (text, label) with label 1 = AI, 0 = human. They isolate
# the schema quirks so the training loop stays generic and easy to extend.
# ``per_class`` caps each class, because corpora like MAGE stream class-runs
# (all-human then all-AI); capping per class keeps a bounded read balanced.


def _enough(counts: dict[int, int], per_class: int | None) -> bool:
    if per_class is None:
        return False
    return counts.get(0, 0) >= per_class and counts.get(1, 0) >= per_class


def _load_mage(per_class: int | None, split: str, streaming: bool) -> list[tuple[str, int]]:
    from datasets import load_dataset

    data = load_dataset("yaful/MAGE", split=split, streaming=streaming)
    rows: list[tuple[str, int]] = []
    counts: dict[int, int] = {}
    for record in data:
        text = (record.get("text") or "").strip()
        if not text:
            continue
        # MAGE label: 0 = human, 1 = machine.
        label = 1 if int(record.get("label", 0)) == 1 else 0
        rows.append((text, label))
        counts[label] = counts.get(label, 0) + 1
        if _enough(counts, per_class):
            break
    return rows


def _load_hc3(per_class: int | None, split: str, streaming: bool) -> list[tuple[str, int]]:
    from datasets import load_dataset

    # HC3 answers arrive as lists; flatten each into its own sample.
    data = load_dataset("Hello-SimpleAI/HC3", "all", split=split, streaming=streaming)
    rows: list[tuple[str, int]] = []
    counts: dict[int, int] = {}
    for record in data:
        for answer in record.get("human_answers") or []:
            text = (answer or "").strip()
            if text:
                rows.append((text, 0))
                counts[0] = counts.get(0, 0) + 1
        for answer in record.get("chatgpt_answers") or []:
            text = (answer or "").strip()
            if text:
                rows.append((text, 1))
                counts[1] = counts.get(1, 0) + 1
        if _enough(counts, per_class):
            break
    return rows


def _load_gpt_wiki_intro(per_class: int | None, split: str, streaming: bool) -> list[tuple[str, int]]:
    from datasets import load_dataset

    data = load_dataset("aadityaubator/gpt-wiki-intro", split="train", streaming=streaming)
    rows: list[tuple[str, int]] = []
    counts: dict[int, int] = {}
    for record in data:
        human = (record.get("wiki_intro") or "").strip()
        generated = (record.get("generated_intro") or "").strip()
        if human:
            rows.append((human, 0))
            counts[0] = counts.get(0, 0) + 1
        if generated:
            rows.append((generated, 1))
            counts[1] = counts.get(1, 0) + 1
        if _enough(counts, per_class):
            break
    return rows


def _load_raid(per_class: int | None, split: str, streaming: bool) -> list[tuple[str, int]]:
    from datasets import load_dataset

    data = load_dataset("liamdugan/raid", split=split, streaming=streaming)
    rows: list[tuple[str, int]] = []
    counts: dict[int, int] = {}
    for record in data:
        text = (record.get("generation") or "").strip()
        if not text:
            continue
        # RAID marks AI generations with a non-"human" model name.
        label = 1 if str(record.get("model", "human")).lower() != "human" else 0
        rows.append((text, label))
        counts[label] = counts.get(label, 0) + 1
        if _enough(counts, per_class):
            break
    return rows


LOADERS = {
    "mage": _load_mage,
    "hc3": _load_hc3,
    "gpt-wiki-intro": _load_gpt_wiki_intro,
    "raid": _load_raid,
}


def _balance(rows: list[tuple[str, int]], max_per_class: int | None) -> list[tuple[str, int]]:
    """Cap each class so the fit is balanced and CPU-feasible."""
    human = [row for row in rows if row[1] == 0]
    ai = [row for row in rows if row[1] == 1]
    if max_per_class:
        human = human[:max_per_class]
        ai = ai[:max_per_class]
    return human + ai


def _confusion(labels: list[int], predicted: list[int]) -> dict[str, int]:
    tp = sum(1 for a, b in zip(labels, predicted) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(labels, predicted) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(labels, predicted) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(labels, predicted) if a == 1 and b == 0)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=DATASETS, default="mage")
    parser.add_argument("--eval-dataset", choices=DATASETS, default=None,
                        help="optional second corpus for an independent benchmark")
    parser.add_argument("--model", default="distilroberta-base",
                        help="base checkpoint (CPU-friendly default; try microsoft/deberta-v3-small for accuracy)")
    parser.add_argument("--max-per-class", type=int, default=3000)
    parser.add_argument("--eval-per-class", type=int, default=1000)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--streaming", action="store_true",
                        help="stream the corpus instead of downloading it all")
    parser.add_argument("--dry-run", action="store_true",
                        help="tiny end-to-end check: 32 samples, 1 step, no persistence")
    args = parser.parse_args()

    if args.dry_run:
        args.max_per_class = 16
        args.eval_per_class = 16
        args.epochs = 1.0
        args.streaming = True
        args.no_save = True
        args.batch_size = 8
        args.max_length = 128
        args.model = os.environ.get("HUMANISEAI_DRYRUN_MODEL", "hf-internal-testing/tiny-random-roberta")

    try:
        import numpy as np
        import torch
        from datasets import ClassLabel, Dataset, Features, Value
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover - depends on environment
        print(f"Training needs transformers + torch + datasets: {exc}")
        return 1

    if not torch.cuda.is_available():
        print("No CUDA device found; training on CPU (slower). Reduce --max-per-class if needed.")

    print(f"Loading dataset '{args.dataset}' ...")
    raw = LOADERS[args.dataset](args.max_per_class, "train", args.streaming)
    rows = _balance(raw, args.max_per_class)
    human_n = sum(1 for _, label in rows if label == 0)
    ai_n = len(rows) - human_n
    print(f"  {len(rows)} samples ({human_n} human / {ai_n} AI)")
    if human_n == 0 or ai_n == 0:
        print("Dataset yielded only one class; aborting.")
        return 1

    texts = [text for text, _ in rows]
    labels = [label for _, label in rows]
    features = Features(
        {"text": Value("string"), "label": ClassLabel(num_classes=2, names=["human", "ai"])}
    )
    split = Dataset.from_dict({"text": texts, "label": labels}, features=features).train_test_split(
        test_size=args.test_size, seed=42, stratify_by_column="label"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length, padding="max_length")

    encoded = split.map(tokenize, batched=True)

    id2label = {0: "human", 1: "ai"}
    label2id = {"human": 0, "ai": 1}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label=id2label, label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    def metrics(eval_pred):
        logits, truth = eval_pred
        predictions = np.argmax(logits, axis=-1)
        confusion = _confusion(list(truth), list(predictions))
        total = sum(confusion.values()) or 1
        precision = confusion["tp"] / (confusion["tp"] + confusion["fp"]) if confusion["tp"] + confusion["fp"] else 0.0
        recall = confusion["tp"] / (confusion["tp"] + confusion["fn"]) if confusion["tp"] + confusion["fn"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "accuracy": (confusion["tp"] + confusion["tn"]) / total,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "_checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        seed=42,
        max_steps=1 if args.dry_run else -1,
        use_cpu=not torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded["train"],
        eval_dataset=encoded["test"],
        compute_metrics=metrics,
    )
    trainer.train()
    holdout = trainer.evaluate()
    holdout_confusion = _confusion(
        list(encoded["test"]["label"]),
        list(np.argmax(trainer.predict(encoded["test"]).predictions, axis=-1)),
    )

    # Optional independent benchmark on a different corpus (honest generalisation).
    benchmark_confusion = holdout_confusion
    benchmark_dataset = args.dataset
    benchmark_samples = len(encoded["test"]["label"])
    if args.eval_dataset:
        print(f"Evaluating on independent corpus '{args.eval_dataset}' ...")
        eval_raw = LOADERS[args.eval_dataset](args.eval_per_class, "test", args.streaming)
        eval_rows = _balance(eval_raw, args.eval_per_class)
        eval_ds = Dataset.from_dict(
            {"text": [t for t, _ in eval_rows], "label": [l for _, l in eval_rows]}
        ).map(tokenize, batched=True)
        predictions = np.argmax(trainer.predict(eval_ds).predictions, axis=-1)
        benchmark_confusion = _confusion(list(eval_ds["label"]), list(predictions))
        benchmark_dataset = args.eval_dataset
        benchmark_samples = len(eval_ds["label"])

    total = sum(benchmark_confusion.values()) or 1
    accuracy = (benchmark_confusion["tp"] + benchmark_confusion["tn"]) / total
    human_total = benchmark_confusion["fp"] + benchmark_confusion["tn"]
    fp_rate = benchmark_confusion["fp"] / human_total if human_total else None

    benchmark = {
        "dataset": benchmark_dataset,
        "samples": benchmark_samples,
        "model": args.model,
        "algorithm": "transformer_sequence_classification",
        "threshold": 0.5,
        "accuracy": round(float(accuracy), 4),
        "false_positive_rate": None if fp_rate is None else round(float(fp_rate), 4),
        "confusion_matrix": benchmark_confusion,
        "train_examples": len(encoded["train"]["label"]),
        "holdout": {
            "accuracy": round(float(holdout.get("eval_accuracy", 0.0)), 4),
            "precision": round(float(holdout.get("eval_precision", 0.0)), 4),
            "recall": round(float(holdout.get("eval_recall", 0.0)), 4),
            "f1": round(float(holdout.get("eval_f1", 0.0)), 4),
        },
        "note": (
            "Measured on a held-out split of the named corpus. Validate on an "
            "independent, representative sample before quoting accuracy publicly."
        ),
    }
    print(json.dumps(benchmark, indent=2))

    if args.no_save:
        print("\n--dry-run/--no-save: nothing persisted.")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    metadata = {
        "name": "HAI-DX-Transformer",
        "version": "1.0-transformer",
        "base_model": args.model,
        "dataset": args.dataset,
        "labels": label2id,
        "benchmark": benchmark,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    args.benchmark.parent.mkdir(parents=True, exist_ok=True)
    args.benchmark.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    print(f"\nSaved model to {args.output_dir}")
    print(f"Saved measured benchmark to {args.benchmark}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
