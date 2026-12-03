"""Run a repeatable HumaniseAI vs manually supplied comparison.

Examples:
  python scripts/compare_writing_tools.py
  python scripts/compare_writing_tools.py --quillbot-results quillbot_outputs.json

QuillBot output is supplied manually by the user. This script does not access,
scrape or automate QuillBot. All metrics are computed locally.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_engine.comparative_evaluation import compare_output, time_call  # noqa: E402
from ai_engine.config import WritingConfig, WritingMode  # noqa: E402
from ai_engine.engine import build_engine  # noqa: E402
from ai_engine.lexicon import load_lexicon  # noqa: E402


def load_corpus(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark corpus must be a non-empty JSON list.")
    for item in cases:
        if not all(key in item for key in ("id", "domain", "source")):
            raise ValueError("Every case needs id, domain and source fields.")
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "evaluation" / "benchmark_corpus.json")
    parser.add_argument("--quillbot-results", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation" / "results")
    parser.add_argument("--modes", default="human_written,academic,paraphrase,simple")
    args = parser.parse_args()

    corpus = load_corpus(args.corpus)
    modes = [WritingMode(value.strip()) for value in args.modes.split(",") if value.strip()]
    manual = {}
    if args.quillbot_results:
        manual = json.loads(args.quillbot_results.read_text(encoding="utf-8"))
        if not isinstance(manual, dict):
            raise ValueError("QuillBot results must be a JSON object keyed by case id.")

    engine = build_engine(load_lexicon(use_asset=False))
    records = []
    for case in corpus:
        source = case["source"]
        for mode in modes:
            config = WritingConfig(mode=mode, seed=42, use_asset_lexicon=False)
            output, elapsed = time_call(lambda: engine.process(source, config).text)
            row = compare_output(source, output, f"HumaniseAI:{mode.value}", case["id"], elapsed)
            row["domain"] = case["domain"]
            row["output_text"] = output
            records.append(row)
        if case["id"] in manual:
            item = manual[case["id"]]
            output = item.get("output", "") if isinstance(item, dict) else str(item)
            if output.strip():
                row = compare_output(source, output, "QuillBot:manual", case["id"])
                row["domain"] = case["domain"]
                row["elapsed_ms"] = item.get("elapsed_ms") if isinstance(item, dict) else None
                row["output_text"] = output
                records.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus": str(args.corpus.name),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or "not reported",
            "ollama_used": False,
            "network_calls": False,
        },
        "methodology": {
            "automated": ["word and sentence counts", "Flesch reading ease",
                          "trigram repetition", "lexical overlap", "exact protected-span retention",
                          "existing deterministic quality checks", "local elapsed time"],
            "human_review_required": ["meaning preservation", "grammar quality",
                                      "clarity", "contextual fit", "factual accuracy"],
            "limitations": [
                "This is a descriptive benchmark, not proof of semantic equivalence.",
                "No AI-detector score is measured or optimised.",
                "QuillBot results are manual user-supplied outputs; no scraping or API access occurs.",
                "Latency is comparable only when hardware, network conditions and settings are recorded.",
                "Do not rank tools until the same inputs, settings and review rubric are used."
            ],
        },
        "results": records,
    }
    json_path = args.output_dir / f"writing_tools_comparison_{stamp}.json"
    csv_path = args.output_dir / f"writing_tools_comparison_{stamp}.csv"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    columns = ["case_id", "domain", "tool", "source_word_count", "output_word_count",
               "word_count_ratio", "elapsed_ms", "characters_per_second",
               "readability_delta", "lexical_overlap", "protected_spans",
               "quality_checks", "human_review"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow({key: json.dumps(record.get(key), ensure_ascii=False)
                             if isinstance(record.get(key), (dict, list))
                             else record.get(key) for key in columns})
    print(f"Cases: {len(corpus)} | outputs: {len(records)}")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print("Human review fields are intentionally blank; no tool is ranked automatically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
