"""Train, test and export the small detector that ships with the app.

Fine-tunes MiniLM (Apache-2.0) on openly licensed human and AI writing, then
writes 8-bit weights that ``detection_engine/compact_transformer.py`` runs with
NumPy. Needs PyTorch, transformers, safetensors and scikit-learn.

Download these repositories into one folder first:

* vivek3141/ghostbuster-data (CC BY 3.0): essays, news and stories
* botianzhe/CHEAT (MIT): research abstracts
* rexshijaku/chatgpt-generated-text-detection-corpus (MIT): short essays
* baoguangsheng/fast-detect-gpt (MIT): GPT-3.5 and GPT-4, used for calibration
* xxiaoyuuuu/EvoBench and NLP2CT/DetectRL: used for testing only, never training

    python training/scripts/train_compact_detector.py --data DIR --encoder DIR --work DIR
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai_engine.textutils import sentence_spans  # noqa: E402
from detection_engine.compact_transformer import RESOURCE, WINDOW_TOKENS, normalise  # noqa: E402

STYLES = ("gpt", "gpt_prompt1", "gpt_prompt2", "gpt_semantic", "gpt_writing", "claude")
_PREFIX = re.compile(r"^\s*(?:(?:essay )?prompt:.*?(?:\n\s*essay:\s*|\n\s*\n)|(?:title|headline):[^\n]*\n)", re.IGNORECASE | re.DOTALL)
_REFUSAL = re.compile(r"\bas an ai\b|language model|i cannot fulfill|i'm sorry, (?:but )?i", re.IGNORECASE)


def find(data: Path, name: str) -> Path:
    return next(path for path in sorted(data.iterdir()) if path.name.lower().startswith(name.lower()))


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def crop(text: str, low: int, high: int, rng: random.Random) -> str | None:
    """A run of whole sentences, so length says nothing about the author."""
    text = normalise(text)
    spans = sentence_spans(text)
    target = rng.randint(low, high)
    counts = [len(span.text.split()) for span in spans]
    if sum(counts) < low:
        return None
    last = len(spans)
    while last > 1 and sum(counts[last - 1:]) < target:
        last -= 1
    start = rng.randrange(last)
    end, words = start, 0
    while end < len(spans) and words < target:
        words += counts[end]
        end += 1
    piece = " ".join(text[spans[start].start:spans[end - 1].end].split()[: high + 20])
    return piece if words >= low and not _REFUSAL.search(piece) else None


def training_rows(data: Path, rng: random.Random) -> list[dict]:
    """Each group holds the human and AI answers to one prompt."""
    rows: list[dict] = []

    def add(text: str, label: int, group: str, domain: str, copies: int) -> None:
        for _ in range(copies):
            piece = crop(text, 35, 125, rng)
            if piece:
                rows.append({"text": piece, "label": label, "group": group, "domain": domain})

    ghost = find(data, "ghostbuster")
    for domain in ("essay", "wp", "reuter"):
        base = ghost / domain
        names = [path.relative_to(base / "human") for path in sorted((base / "human").rglob("*.txt"))]
        for name in names:
            group = f"{domain}:{name}"
            add(read(base / "human" / name), 0, group, domain, 3)
            for style in rng.sample(STYLES, 3):
                add(_PREFIX.sub("", read(base / style / name)), 1, group, domain, 1)

    abstracts: dict[str, dict[str, str]] = {}
    folder = find(data, "CHEAT") / "data"
    for kind in ("init", "chatgpt-generation"):
        with (folder / f"ieee-{kind}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                abstracts.setdefault(str(item["id"]), {})[kind] = item.get("abstract") or ""
    both = sorted(key for key, value in abstracts.items() if len(value) == 2)
    for key in rng.sample(both, min(3200, len(both))):
        add(abstracts[key]["init"], 0, f"abstract:{key}", "abstract", 1)
        add(abstracts[key]["chatgpt-generation"], 1, f"abstract:{key}", "abstract", 1)

    corpus = find(data, "chatgpt-generated") / "full_texts"
    for path in sorted((corpus / "human").glob("*.txt")):
        add(read(path), 0, f"toefl:{path.name}", "short-essay", 3)
        add(read(corpus / "chatgpt" / path.name), 1, f"toefl:{path.name}", "short-essay", 3)
    return rows


def calibration_rows(data: Path) -> list[dict]:
    """Other subjects and a stronger model than most of the training text."""
    rows = []
    for path in sorted((find(data, "fast-detect-gpt") / "exp_gpt3to4" / "data").glob("*.raw_data.json")):
        if "davinci" in path.name:
            continue
        payload = json.loads(read(path))
        domain = path.name.split("_")[0]
        rows += [{"text": text, "label": 0, "source": domain} for text in payload["original"]]
        rows += [{"text": text, "label": 1, "source": path.name.split("_")[1]} for text in payload["sampled"]]
    return unique(rows)


def unique(rows: list[dict]) -> list[dict]:
    seen: set[str] = set()
    output = []
    for row in rows:
        key = normalise(row["text"])[:200]
        if key not in seen and len(row["text"].split()) >= 40:
            seen.add(key)
            output.append(row)
    return output


def _shingles(text: str) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    return {hash(tuple(words[index:index + 12])) for index in range(len(words) - 11)}


def test_sets(data: Path, rng: random.Random) -> dict[str, list[dict]]:
    """Sources the model never saw, without texts that also occur in training.

    Some public collections share human texts, so any test text with 12-word
    runs in common with the training sources is dropped.
    """
    ghost = find(data, "ghostbuster")
    known: set[int] = set()
    for domain in ("essay", "wp", "reuter"):
        for path in (ghost / domain / "human").rglob("*.txt"):
            known |= _shingles(read(path))
    for line in read(find(data, "CHEAT") / "data" / "ieee-init.jsonl").splitlines():
        known |= _shingles(json.loads(line).get("abstract") or "")
    for path in (find(data, "chatgpt-generated") / "full_texts" / "human").glob("*.txt"):
        known |= _shingles(read(path))
    sets = _all_test_sets(data, rng)
    return {name: [row for row in rows if len(_shingles(row["text"]) & known) < 3] for name, rows in sets.items()}


def _all_test_sets(data: Path, rng: random.Random) -> dict[str, list[dict]]:
    sets: dict[str, list[dict]] = {}
    evo = find(data, "EvoBench")
    calibration_humans = {normalise(row["text"])[:200] for row in calibration_rows(data)}
    for family in ("Claude", "Gemini", "GPT4o", "GPT4", "LLaMA3", "Qwen"):
        folders = [path for path in evo.iterdir() if path.name.lower().replace("-", "") == family.lower()]
        rows = []
        for folder in folders:
            for path in sorted(folder.rglob("*.raw_data.json")):
                if "ablation" in path.parts or "other_llms" in path.parts or path.name.startswith("harmful"):
                    continue
                payload = json.loads(read(path))
                rows += [{"text": text, "label": 1} for text in payload["sampled"]]
                rows += [{"text": text, "label": 0} for text in payload["original"]]
        rows = [row for row in unique(rows) if normalise(row["text"])[:200] not in calibration_humans]
        sets[f"EvoBench {family}"] = balance(rows, 300, rng)
    folder = find(data, "DetectRL") / "Benchmark" / "Benchmark_Data"
    for path in sorted((folder / "Multi_LLM").glob("*_test.json")):
        rows = [{"text": item["text"], "label": int(item["label"] != "human")} for item in json.loads(read(path))]
        sets["DetectRL " + path.stem.split("_")[2]] = balance(unique(rows), 300, rng)
    other = find(data, "ghostbuster") / "other"
    for name, title in [("bawe", "UK student essays"), ("toefl91", "TOEFL essays"), ("ets", "English learners (ETS)"),
                        ("lang8", "English learners (Lang-8)"), ("pelic", "English learners (PELIC)")]:
        rows = unique([{"text": " ".join(read(path).split()[:600]), "label": 0} for path in sorted((other / name).glob("*.txt"))])
        sets[f"Human: {title}"] = rng.sample(rows, min(300, len(rows)))
    return sets


def balance(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    output = []
    for label in (0, 1):
        chosen = [row for row in rows if row["label"] == label]
        output += rng.sample(chosen, min(count, len(chosen)))
    return output


def build_model(encoder: Path):
    import torch
    from safetensors.torch import load_file
    from transformers import BertConfig, BertModel

    config = json.loads(read(encoder / "config.json"))
    keep = ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "max_position_embeddings")
    base = BertModel(BertConfig(**{key: config[key] for key in keep}, hidden_dropout_prob=0.1), add_pooling_layer=False)
    state = {key: value.float() for key, value in load_file(str(next(encoder.glob("*.safetensors")))).items()}
    missing = base.load_state_dict(state, strict=False).missing_keys
    assert not missing, missing

    class Detector(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = base
            self.classifier = torch.nn.Linear(config["hidden_size"], 1)

        def forward(self, ids, mask):
            hidden = self.base(input_ids=ids, attention_mask=mask).last_hidden_state
            weights = mask.unsqueeze(-1).float()
            return self.classifier((hidden * weights).sum(1) / weights.sum(1)).squeeze(-1)

    return Detector(), config


def export(model, config: dict, vocabulary: list[str], meta: dict, path: Path) -> None:
    """Store every matrix as int8 with one scale per row."""
    import numpy as np

    arrays: dict = {"vocabulary": np.array("\n".join(vocabulary)), "meta": np.array(json.dumps(meta))}
    state = {**{key: value for key, value in model.base.state_dict().items() if "position_ids" not in key},
             "classifier.weight": model.classifier.weight, "classifier.bias": model.classifier.bias}
    for name, value in state.items():
        array = value.detach().numpy().astype(np.float32)
        if name.endswith("position_embeddings.weight"):
            array = array[: WINDOW_TOKENS + 2]
        if array.ndim == 2 and array.shape[0] > 2:
            scale = np.maximum(np.abs(array).max(1, keepdims=True), 1e-8) / 127
            arrays[f"w:{name}"] = np.round(array / scale).astype(np.int8)
            arrays[f"s:{name}"] = scale.astype(np.float32)
        else:
            arrays[f"w:{name}"] = array
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def train_word_model(train: list[dict], path: Path) -> None:
    """The built-in word-pattern classifier (``detection_engine/word_model.py``)."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    from detection_engine.word_model import TOKEN

    vectorizer = TfidfVectorizer(token_pattern=TOKEN, ngram_range=(1, 2), min_df=5, max_features=40000, sublinear_tf=True)
    matrix = vectorizer.fit_transform([row["text"] for row in train])
    model = LogisticRegression(C=3, max_iter=400).fit(matrix, [row["label"] for row in train])
    meta = {"version": "5.0-word-patterns", "name": "Word patterns", "training_examples": len(train)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, terms=np.array("\n".join(vectorizer.get_feature_names_out())), idf=vectorizer.idf_.astype(np.float16),
        coef=model.coef_[0].astype(np.float16), intercept=np.array(model.intercept_[0]), meta=np.array(json.dumps(meta)))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True, help="config.json, tokenizer.json and safetensors weights")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--limit", type=int, default=0, help="use only this many rows (smoke test)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=RESOURCE)
    parser.add_argument("--words-only", action="store_true", help="train only the word-pattern classifier")
    args = parser.parse_args()

    os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "16")
    import torch

    from detection_engine.compact_transformer import WordPiece

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    tokens = json.loads(read(args.encoder / "tokenizer.json"))["model"]["vocab"]
    vocabulary = sorted(tokens, key=tokens.get)
    tokenizer = WordPiece(vocabulary)

    rows = training_rows(args.data, rng)
    groups = sorted({row["group"] for row in rows})
    rng.shuffle(groups)
    held = set(groups[: len(groups) // 12])
    train = [row for row in rows if row["group"] not in held]
    check = [row for row in rows if row["group"] in held]
    rng.shuffle(train)
    train = train[: args.limit or None]
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "held_out.json").write_text(json.dumps(check), encoding="utf-8")
    train_word_model(train, args.output.parent / "word_model.npz")
    if args.words_only:
        return 0
    print(f"train {len(train)} (AI {sum(row['label'] for row in train)}) held out {len(check)}", flush=True)

    def encode(row: dict) -> list[int]:
        return [tokenizer.start, *tokenizer.encode(row["text"])[:WINDOW_TOKENS], tokenizer.end]

    samples = [(encode(row), row["label"]) for row in train]
    model, config = build_model(args.encoder)
    for parameter in model.base.embeddings.parameters():
        parameter.requires_grad_(False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.01)
    total = args.epochs * (len(samples) // args.batch_size)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / (0.06 * total)) * max(0.02, 1 - step / total))
    ai_share = sum(label for _, label in samples) / len(samples)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - ai_share) / ai_share))

    def batch(items):
        # A few fixed widths keep PyTorch's CPU memory use flat.
        width = -(-max(len(ids) for ids, _ in items) // 32) * 32
        ids = torch.tensor([ids + [0] * (width - len(ids)) for ids, _ in items])
        mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in items])
        return ids, mask, torch.tensor([float(label) for _, label in items])

    try:  # glibc keeps freed blocks; without this a long run grows without limit
        import ctypes

        trim = ctypes.CDLL("libc.so.6").malloc_trim
    except (OSError, AttributeError):
        trim = None

    def release_memory() -> None:
        if trim:
            trim(0)

    started, step, running = time.time(), 0, 0.0
    model.train()
    for _ in range(args.epochs):
        order = samples[:]
        rng.shuffle(order)
        pools = [sorted(order[index:index + 32 * args.batch_size], key=lambda item: len(item[0]))
                 for index in range(0, len(order), 32 * args.batch_size)]
        batches = [pool[index:index + args.batch_size] for pool in pools for index in range(0, len(pool), args.batch_size)]
        rng.shuffle(batches)
        for items in batches:
            ids, mask, labels = batch(items)
            # Smoothed labels keep the model from claiming certainty it lacks.
            loss = loss_fn(model(ids, mask), labels * 0.94 + 0.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            running, step = running * 0.98 + loss.item() * 0.02, step + 1
            if step % 10 == 0:
                release_memory()
            if step % 200 == 0:
                torch.save(model.state_dict(), args.work / "checkpoint.pt")
            if step % 25 == 0:
                print(f"step {step}/{len(batches) * args.epochs} loss {running / (1 - 0.98 ** step):.3f} {time.time() - started:.0f}s", flush=True)
    model.eval()
    torch.save(model.state_dict(), args.work / "model.pt")
    meta = {"heads": config["num_attention_heads"], "layers": config["num_hidden_layers"],
            "training_examples": len(train)}
    export(model, config, vocabulary, meta, args.output)
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
