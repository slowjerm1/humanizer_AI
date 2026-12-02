"""Build a labelled human/AI dataset for the local detector.

The question "more data or more human-vs-AI data?" has one answer: you need
paired data with an honest split. This script builds that pair set from what the
project already has, plus optionally your own imports, and writes a CSV the
trainer accepts:

    python training/scripts/build_detection_dataset.py --output data/detection/labelled.csv
    python training/scripts/train_detector.py data/detection/labelled.csv

Two sources, deliberately kept apart:

``ai``    the project's own generated text (the AI-ism samples plus rewrites of
          them). Synthetic but reproducible, and it matches the failure mode the
          detector must catch.
``human`` real human writing, in priority order:

          1. ``--human-csv`` / ``--human-dir`` (your own corpus — best),
          2. ``--asset-dir``: the ASSET paraphrase dataset already in this repo.
             Its "original" side is human-written Wikipedia text, which is real
             human writing; it is not a sample of student essays, so treat the
             resulting scores as a floor, not a promise.

Only AI text and no human text teaches the model "my template" versus "my other
template", which is worthless, so that combination is refused unless
``--allow-ai-only`` is passed for a smoke test.

Leakage rules, applied automatically:

* the same source text never appears in both train and test,
* near-duplicates (Jaccard >= ``--max-overlap``) across the split are dropped,
* the split is grouped by source document, not by row.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai_engine.config import WritingConfig  # noqa: E402
from ai_engine.engine import build_engine  # noqa: E402
from ai_engine.textutils import words  # noqa: E402

AI_SAMPLES = [
    (
        "Artificial intelligence has transformed numerous industries in recent years. It is important "
        "to note that organizations that utilize AI technologies can significantly enhance operational "
        "efficiency. Furthermore, AI systems have the ability to analyze copious amounts of data in "
        "order to facilitate informed decision making. In conclusion, the implementation of AI solutions "
        "represents a paradigm shift in modern business practices."
    ),
    (
        "Climate change is one of the most pressing challenges facing the world today. It refers to "
        "long-term changes in temperature, rainfall, wind patterns, and other elements of the Earth's "
        "climate system. Furthermore, it is important to note that mitigation strategies play a crucial "
        "role in addressing these impacts."
    ),
    (
        "It is worth noting that technology has become an integral part of modern education. Numerous "
        "studies have demonstrated that digital tools can facilitate student engagement and enhance "
        "learning outcomes. However, it is important to acknowledge that the implementation of such "
        "tools requires adequate training and infrastructure."
    ),
    (
        "Physical activity plays a pivotal role in maintaining overall health and well-being. Regular "
        "exercise has been shown to reduce the risk of numerous chronic diseases. Moreover, physical "
        "activity has the ability to improve mental health by reducing symptoms of anxiety and depression."
    ),
    (
        "The implementation of renewable energy policies has the potential to significantly reduce "
        "carbon emissions. It is important to note that governments must utilize a combination of "
        "incentives and regulations in order to facilitate the transition. In conclusion, a comprehensive "
        "approach is essential."
    ),
]

MIN_WORDS = 60
ASSET_WINDOW = 120
ASSET_ORIGINAL_FILES = ("asset.valid.orig", "asset.test.orig")
ASSET_SIMPLE_FILES = ("asset.valid.simp.0", "asset.test.simp.0")


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in words(text) if len(token) > 3}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _read_text_files(directory: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".txt", ".md"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if len(words(text)) >= MIN_WORDS:
            rows.append((path.stem, text))
    return rows


def _read_csv(path: Path, text_column: str) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with path.open(newline="", encoding="utf-8", errors="ignore") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            text = (row.get(text_column) or "").strip()
            if len(words(text)) >= MIN_WORDS:
                rows.append((f"{path.stem}-{index}", text))
    return rows


def _read_asset(
    directory: Path,
    limit: int,
    include_rewrites: bool,
    window: int = ASSET_WINDOW,
) -> list[tuple[str, str]]:
    """ASSET originals are human; the simplifications are model rewrites.

    ASSET lines are single sentences (median 17 words), far below the 60-word
    unit the classifier wants. Consecutive originals from the same file are
    joined into ~120-word documents, which also gives the split a real document
    boundary to group on.
    """
    rows: list[tuple[str, str]] = []
    files = list(ASSET_ORIGINAL_FILES) + (list(ASSET_SIMPLE_FILES) if include_rewrites else [])
    for name in files:
        path = directory / name
        if not path.exists():
            continue
        label = "ai" if ".simp." in name else "human"
        with path.open(encoding="utf-8", errors="ignore") as handle:
            buffer: list[str] = []
            for line in handle:
                text = line.strip()
                if text:
                    buffer.append(text)
                if len(words(" ".join(buffer))) >= window:
                    rows.append((f"{name}-{len(rows)}", f"{label}|{' '.join(buffer)}"))
                    buffer = []
                    if len(rows) >= limit:
                        return rows
            if len(words(" ".join(buffer))) >= MIN_WORDS:
                rows.append((f"{name}-{len(rows)}", f"{label}|{' '.join(buffer)}"))
                if len(rows) >= limit:
                    return rows
    return rows


def build(
    human_rows: list[tuple[str, str]],
    output: Path,
    max_overlap: float,
    seed: int,
) -> dict:
    engine = build_engine()
    labelled: list[dict] = []
    for index, prompt in enumerate(AI_SAMPLES):
        for mode in ("human_written", "academic", "formal"):
            variant = engine.process(prompt, WritingConfig(mode=mode, seed=index)).text
            if len(words(variant)) >= MIN_WORDS:
                labelled.append({"group": f"ai-{index}", "text": variant, "label": "ai"})
        # The unrewritten prompt is AI text too. Leaving it out is what makes a
        # model score raw AI output as human: it would only ever see this
        # project's rewrites as the AI class.
        labelled.append({"group": f"raw-{index}", "text": prompt, "label": "ai"})
    for group, payload in human_rows:
        if payload.startswith(("human|", "ai|")):
            label, text = payload.split("|", 1)
        else:
            label, text = "human", payload
        labelled.append({"group": group, "text": text, "label": label})

    # Grouped, seeded split with a near-duplicate guard.
    groups = sorted({row["group"] for row in labelled})
    rng = random.Random(seed)
    rng.shuffle(groups)
    split_at = max(1, int(len(groups) * 0.8))
    train_groups = set(groups[:split_at])
    seen: list[set[str]] = []
    kept: list[dict] = []
    dropped = 0
    for row in labelled:
        signature = _tokens(row["text"])
        if any(_jaccard(signature, other) >= max_overlap for other in seen):
            dropped += 1
            continue
        seen.append(signature)
        row["split"] = "train" if row["group"] in train_groups else "test"
        kept.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["group", "split", "label", "text"])
        writer.writeheader()
        writer.writerows(kept)

    counts: dict[str, int] = {}
    for row in kept:
        key = f"{row['split']}:{row['label']}"
        counts[key] = counts.get(key, 0) + 1
    return {
        "output": str(output),
        "rows": len(kept),
        "dropped_near_duplicates": dropped,
        "counts": counts,
        "ai_sources": len(AI_SAMPLES) * 3,
        "human_sources": len(human_rows),
        "warning": (
            "Without --human-dir or --human-csv there is no real human text in this set. "
            "The resulting model separates this project's templates from each other, not "
            "human writing from AI writing."
        )
        if not human_rows
        else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/detection/labelled.csv"))
    parser.add_argument("--human-dir", type=Path, default=None)
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=None,
        help="Use the bundled ASSET files (originals = human, simplifications = AI).",
    )
    parser.add_argument("--asset-limit", type=int, default=3000)
    parser.add_argument(
        "--include-asset-rewrites",
        action="store_true",
        help="Also label ASSET simplifications as AI (model-written negatives).",
    )
    parser.add_argument("--allow-ai-only", action="store_true")
    parser.add_argument("--human-csv", type=Path, default=None)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--max-overlap", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    human_rows: list[tuple[str, str]] = []
    if args.human_dir:
        human_rows.extend(_read_text_files(args.human_dir))
    if args.human_csv:
        human_rows.extend(_read_csv(args.human_csv, args.text_column))
    if args.asset_dir:
        human_rows.extend(
            _read_asset(args.asset_dir, args.asset_limit, args.include_asset_rewrites)
        )
    if not human_rows and not args.allow_ai_only:
        parser.error(
            "No human text: pass --human-csv, --human-dir or --asset-dir. "
            "AI-only data cannot teach a detector what human writing looks like."
        )

    print(json.dumps(build(human_rows, args.output, args.max_overlap, args.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
