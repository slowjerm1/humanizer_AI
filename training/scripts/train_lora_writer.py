#!/usr/bin/env python3
"""Fine-tune a LoRA adapter for the humanizer on accepted (AI->human) pairs.

The ``/undetectable`` best-of-N loop and the "accept" action collect pairs of
(original AI draft, accepted human rewrite). This script turns those pairs into
a LoRA adapter over a small instruction-tuned base model, so the *generative*
writer can learn this project's own notion of human wording - the lever the
deterministic engine cannot provide.

Honest scope: LoRA needs the ``train`` extra (``pip install 'humaniseai[train]'``
plus a base model you choose and whose licence you accept; nothing is shipped
here). A GPU makes a real run practical; on CPU a small base model is enough to
verify the pipeline end-to-end but trains slowly. The script writes only an
adapter (a few MB) plus an honest ``metadata.json``; it never asserts quality
it did not measure.

Dataset sources, in priority order:

* ``storage/humaniseai.db`` table ``accepted_pairs`` (the live feedback loop),
* ``--csv`` with ``ai_text``/``human_text`` columns.

Example::

    python training/scripts/train_lora_writer.py \
        --base-model Qwen/Qwen2.5-0.5B-Instruct --epochs 1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path(os.environ.get("HUMANISEAI_MODEL_DIR", "models")) / (
    "writing_adapters/lora_humanizer"
)

# The instruction frames the task for the generative model; the response is the
# accepted human rewrite. Keeping it fixed makes the adapter reusable by the same
# prompt at inference time.
PROMPT_TEMPLATE = (
    "Rewrite the text so it reads as if one person wrote it, not an AI assistant. "
    "Vary sentence length, prefer plain verbs, and preserve every fact, number, "
    "citation and technical term exactly. Output only the rewritten text.\n\n"
    "Text:\n{ai}\n\nRewrite:\n"
)


def _load_pairs_from_db(limit: int | None) -> list[tuple[str, str]]:
    from backend.app.database import db

    db.init_db()
    sql = "SELECT ai_text, human_text FROM accepted_pairs ORDER BY created_at"
    if limit:
        sql += f" LIMIT {int(limit)}"
    rows = db.fetch_all(sql)
    return [
        (str(row["ai_text"]).strip(), str(row["human_text"]).strip())
        for row in rows
        if row.get("ai_text") and row.get("human_text")
    ]


def _load_pairs_from_csv(path: Path, limit: int | None) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ai = (row.get("ai_text") or "").strip()
            human = (row.get("human_text") or "").strip()
            if ai and human:
                pairs.append((ai, human))
            if limit and len(pairs) >= limit:
                break
    return pairs


def _require_training_stack() -> dict:
    """Import the optional training stack, or exit with an actionable message."""
    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover - depends on local install
        print(
            "Missing training dependencies: "
            f"{exc}.\nInstall them with:  pip install 'humaniseai[train]'",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    return {
        "torch": torch,
        "LoraConfig": LoraConfig,
        "TaskType": TaskType,
        "get_peft_model": get_peft_model,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "Trainer": Trainer,
        "TrainingArguments": TrainingArguments,
    }


class _PairDataset:
    """Tokenised (prompt, response) examples with the prompt loss-masked.

    Only the human rewrite contributes to the loss, so the adapter learns to
    produce human text given an AI draft, not to reproduce the instruction.
    """

    def __init__(self, pairs, tokenizer, max_length: int) -> None:
        self.rows: list[dict] = []
        eos = tokenizer.eos_token or ""
        for ai, human in pairs:
            prompt_ids = tokenizer(
                PROMPT_TEMPLATE.format(ai=ai), add_special_tokens=False
            )["input_ids"]
            answer_ids = tokenizer(
                human + eos, add_special_tokens=False
            )["input_ids"]
            input_ids = (prompt_ids + answer_ids)[:max_length]
            labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
            if len(prompt_ids) >= max_length:
                continue  # prompt alone overflows; nothing learnable
            self.rows.append({"input_ids": input_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


def _collator(tokenizer, pad_id: int):
    def collate(batch: list[dict]) -> dict:
        width = max(len(row["input_ids"]) for row in batch)
        input_ids, labels, attention = [], [], []
        for row in batch:
            pad = width - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [pad_id] * pad)
            labels.append(row["labels"] + [-100] * pad)
            attention.append([1] * len(row["input_ids"]) + [0] * pad)
        return {
            "input_ids": tokenizer.pad(
                {"input_ids": input_ids}, padding=False, return_tensors="pt"
            )["input_ids"],
            "attention_mask": tokenizer.pad(
                {"input_ids": attention}, padding=False, return_tensors="pt"
            )["input_ids"],
            "labels": tokenizer.pad(
                {"input_ids": labels}, padding=False, return_tensors="pt"
            )["input_ids"],
        }

    return collate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=os.environ.get("HUMANISEAI_LORA_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--csv", type=Path, default=None, help="Read pairs from CSV instead of the database.")
    parser.add_argument("--limit", type=int, default=None, help="Cap the number of pairs used.")
    parser.add_argument("--min-pairs", type=int, default=8, help="Refuse to train below this many pairs.")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    args = parser.parse_args()

    # -- data --------------------------------------------------------------
    if args.csv is not None:
        if not args.csv.exists():
            print(f"CSV not found: {args.csv}", file=sys.stderr)
            return 1
        pairs = _load_pairs_from_csv(args.csv, args.limit)
        source = str(args.csv)
    else:
        pairs = _load_pairs_from_db(args.limit)
        source = "database:accepted_pairs"

    if len(pairs) < args.min_pairs:
        print(
            f"Only {len(pairs)} accepted pair(s) available (need >= {args.min_pairs}). "
            "Accept more rewrites in the app first, or pass --csv with ai_text/human_text columns.",
            file=sys.stderr,
        )
        return 1
    print(f"Training on {len(pairs)} pair(s) from {source}.")

    stack = _require_training_stack()
    torch = stack["torch"]

    tokenizer = stack["AutoTokenizer"].from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    model = stack["AutoModelForCausalLM"].from_pretrained(
        args.base_model, torch_dtype=torch.float16 if use_cuda else torch.float32
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = stack["LoraConfig"](
        task_type=stack["TaskType"].CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules="all-linear",
    )
    model = stack["get_peft_model"](model, lora_config)
    model.print_trainable_parameters()

    dataset = _PairDataset(pairs, tokenizer, args.max_length)
    if len(dataset) == 0:
        print("All pairs exceeded --max-length; raising it would be required.", file=sys.stderr)
        return 1

    training_args = stack["TrainingArguments"](
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        fp16=use_cuda,
    )
    trainer = stack["Trainer"](
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=_collator(tokenizer, tokenizer.pad_token_id),
    )
    result = trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    metadata = {
        "base_model": args.base_model,
        "pairs": len(dataset),
        "source": source,
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "final_loss": round(float(result.training_loss), 4),
        "device": "cuda" if use_cuda else "cpu",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "LoRA adapter over the base model, trained on accepted AI->human pairs. "
            "Serve it by merging the adapter into the base model; the loss is a "
            "training signal, not a quality benchmark."
        ),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved adapter to {args.output_dir} (final loss {metadata['final_loss']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
