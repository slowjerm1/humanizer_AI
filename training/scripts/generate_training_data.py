#!/usr/bin/env python3
"""Generate a labelled corpus for calibrating and training the local detectors.

AI samples are produced by whichever cloud LLM providers have API keys set
(groq / gemini / openrouter), and each row is tagged with the generator so the
same file can train both the binary detector and the multi-class attribution
model. Human samples come from real, human-written material you already have:

* ``--human-csv``  - a CSV with a text column, or
* ``--human-dir``  - a folder of ``.txt`` / ``.md`` / ``.docx`` / ``.pdf``
  documents; each is split into paragraphs and the substantial ones are kept.

Either way nothing is fabricated and no external download is required.

Outputs two CSVs:

* ``detection.csv``   - ``text,label`` where label is ``ai`` or ``human``
* ``attribution.csv`` - ``text,label`` where label is the generator name

Generation spends real API quota (free tiers are rate-limited), so the defaults
are deliberately small. Run with a modest ``--per-provider`` first.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai_engine.adapters.cloud import CLOUD_PROVIDERS, CloudAdapter  # noqa: E402
from backend.app.core.config import settings  # noqa: E402

# Neutral prompts that avoid facts a model might refuse; the point is style, not content.
PROMPTS = [
    "In three short paragraphs, explain why urban green spaces matter for public health.",
    "Write a concise introduction to the challenges of sustainable agriculture.",
    "Summarise, in about 120 words, how remote work changes team communication.",
    "Describe the trade-offs of electric vehicles for a general audience.",
    "Write a short academic paragraph on the importance of peer review.",
    "Explain, at a high level, why sleep affects learning and memory.",
    "Draft a brief discussion of renewable energy adoption in developing regions.",
    "Write two paragraphs on how AI is used in modern healthcare diagnostics.",
]

# Map an OpenRouter free-model id to the family it represents, so attribution
# classes stay meaningful even though OpenRouter fronts many models.
PROVIDER_LABEL = {"groq": "llama", "gemini": "gemini", "openrouter": "openrouter"}


def _configured_providers() -> list[str]:
    attrs = {
        "groq": settings.groq_api_key,
        "openrouter": settings.openrouter_api_key,
        "gemini": settings.gemini_api_key,
    }
    return [pid for pid, key in attrs.items() if key and pid in CLOUD_PROVIDERS]


def _generate(provider: str, prompt: str) -> str:
    from ai_engine.adapters.cloud import _chat  # local import avoids a cycle at module load

    key_attr = {
        "groq": "groq_api_key",
        "openrouter": "openrouter_api_key",
        "gemini": "gemini_api_key",
    }
    adapter = CloudAdapter(provider=provider, api_key=getattr(settings, key_attr[provider], ""))
    spec = CLOUD_PROVIDERS[provider]
    messages = [
        {"role": "system", "content": "You are a helpful writing assistant."},
        {"role": "user", "content": prompt},
    ]
    return _chat(spec["base_url"], adapter.api_key, adapter.model, messages, temperature=0.7)


def _read_human(csv_path: Path, text_column: str, min_words: int = 40) -> list[str]:
    rows: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if text_column not in (reader.fieldnames or []):
            raise ValueError(f"Human CSV is missing text column {text_column!r}")
        for row in reader:
            text = (row.get(text_column) or "").strip()
            if len(text.split()) >= min_words:
                rows.append(text)
    return rows


DOCUMENT_SUFFIXES = {".txt", ".md", ".text", ".docx", ".pdf"}


def _read_human_dir(directory: Path, min_words: int = 40) -> list[str]:
    """Extract human-written paragraphs from a folder of documents.

    Reuses the project's own extractor so .txt/.md/.docx/.pdf all work; each
    document is split into paragraphs and only substantial ones are kept, since
    short headings and captions are poor style samples.
    """
    from document_processing.extractors import extract_document  # noqa: PLC0415
    from document_processing.segmentation import split_paragraphs  # noqa: PLC0415

    rows: list[str] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in DOCUMENT_SUFFIXES:
            continue
        try:
            document = extract_document(path.read_bytes(), path.name)
        except (ValueError, RuntimeError, OSError) as exc:  # keep going on bad files
            print(f"  skipped {path.name}: {exc}")
            continue
        for paragraph in split_paragraphs(document.text):
            text = paragraph.strip()
            if len(text.split()) >= min_words:
                rows.append(text)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-csv", type=Path, default=None, help="CSV of human-written text")
    parser.add_argument("--human-text-column", default="text")
    parser.add_argument(
        "--human-dir",
        type=Path,
        default=None,
        help="folder of .txt/.md/.docx/.pdf documents to extract human text from",
    )
    parser.add_argument("--min-words", type=int, default=40, help="minimum words per human sample")
    parser.add_argument("--output-dir", type=Path, default=Path("storage/generated_dataset"))
    parser.add_argument("--per-provider", type=int, default=8, help="samples per provider")
    parser.add_argument("--sleep", type=float, default=1.5, help="seconds between calls")
    args = parser.parse_args()

    providers = _configured_providers()
    if not providers:
        print("No cloud provider keys are configured. Set GROQ_API_KEY / GEMINI_API_KEY / "
              "OPENROUTER_API_KEY in .env first.")
        return 1

    human: list[str] = []
    if args.human_csv:
        human += _read_human(args.human_csv, args.human_text_column, args.min_words)
    if args.human_dir:
        if not args.human_dir.is_dir():
            print(f"--human-dir {args.human_dir} is not a directory.")
            return 1
        found = _read_human_dir(args.human_dir, args.min_words)
        print(f"Extracted {len(found)} human samples from {args.human_dir}")
        human += found
    if not human:
        print("Warning: no --human-csv or --human-dir supplied, so only AI rows will be "
              "written. Calibration and detector training need human examples too.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detection_rows: list[tuple[str, str]] = [(text, "human") for text in human]
    attribution_rows: list[tuple[str, str]] = [(text, "human") for text in human]

    for provider in providers:
        family = PROVIDER_LABEL.get(provider, provider)
        for index in range(args.per_provider):
            prompt = PROMPTS[index % len(PROMPTS)]
            try:
                text = _generate(provider, prompt)
            except Exception as exc:  # noqa: BLE001 - keep generating the rest
                print(f"  {provider} sample {index + 1} failed: {exc}")
                continue
            detection_rows.append((text, "ai"))
            attribution_rows.append((text, family))
            print(f"  {provider} ({family}) sample {index + 1}: {len(text.split())} words")
            time.sleep(args.sleep)

    detection_path = args.output_dir / "detection.csv"
    attribution_path = args.output_dir / "attribution.csv"
    for path, rows in ((detection_path, detection_rows), (attribution_path, attribution_rows)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["text", "label"])
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {path}")
    print("\nNext steps:")
    print(f"  POST /api/v1/models/calibrate        {{\"csv_path\": \"{detection_path.as_posix()}\"}}")
    print(f"  POST /api/v1/models/train-detector   {{...}}  # via /training/dataset")
    print(f"  POST /api/v1/models/train-attribution {{\"csv_path\": \"{attribution_path.as_posix()}\"}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
