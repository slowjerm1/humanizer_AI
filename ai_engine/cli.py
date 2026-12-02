"""Command-line interface for local HumaniseAI operations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ai_engine import __version__
from ai_engine.config import WritingConfig, WritingMode
from ai_engine.engine import build_engine
from ai_engine.lexicon import (
    build_asset_lexicon,
    data_dir,
    export_writing_examples,
    lexicon_path,
    load_lexicon,
)
from ai_engine.robustness import RAID_RATES, robustness_report


def _read_input(path: str | None) -> str:
    if not path or path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8")


def _cmd_write(args: argparse.Namespace) -> int:
    config = WritingConfig()
    if args.config:
        config = WritingConfig.from_dict(json.loads(Path(args.config).read_text()))
    if args.mode:
        config.mode = WritingMode(args.mode)
    if args.seed is not None:
        config.seed = args.seed
    if args.lexicon:
        config.lexicon_path = args.lexicon
    engine = build_engine(load_lexicon(config.lexicon_path, config.use_asset_lexicon))
    result = engine.process(_read_input(args.input), config)
    output = result.text
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
    else:
        print(output)
    if args.report:
        Path(args.report).write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return 0


def _cmd_build_lexicon(args: argparse.Namespace) -> int:
    base = Path(args.data_dir) if args.data_dir else data_dir()
    output = build_asset_lexicon(
        base=base,
        source_dir=Path(args.source_dir) if args.source_dir else None,
        min_count=args.min_count,
        force=args.force,
    )
    lexicon = load_lexicon(output)
    print(f"Lexicon written to {output} ({lexicon.size} source words)")
    if args.export_examples:
        destination = export_writing_examples(base)
        print(f"Writing examples written to {destination}")
    return 0


def _cmd_robustness(args: argparse.Namespace) -> int:
    text = _read_input(args.input)
    if args.attack:
        from ai_engine.robustness import apply_attack

        result = apply_attack(text, args.attack, seed=args.seed)
        print(result.text)
        return 0

    def score_fn(value: str) -> float:
        from detection_engine.service import DetectionService

        return DetectionService().analyse(value, include_sentences=False)["score"]

    report = robustness_report(text, score_fn, seed=args.seed)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_info(_: argparse.Namespace) -> int:
    lexicon = load_lexicon()
    print(f"HumaniseAI {__version__}")
    print("Engine: deterministic, local, no third-party LLM")
    print(f"Lexicon: {lexicon.source}")
    print(f"Lexicon entries: {lexicon.size}")
    print(f"Data directory: {data_dir()}")
    print(f"ASSET lexicon present: {lexicon_path().exists()}")
    print("RAID attacks:")
    for name, rate in RAID_RATES.items():
        print(f"  {name:22s} theta={rate}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="humaniseai",
        description="Local, deterministic writing and detector-robustness toolkit.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    write = subparsers.add_parser("write", help="Transform text with a writing mode.")
    write.add_argument("input", nargs="?", help="Input file (default: stdin)")
    write.add_argument("-o", "--output", help="Output file")
    write.add_argument("-m", "--mode", choices=[mode.value for mode in WritingMode])
    write.add_argument("-c", "--config", help="JSON configuration file")
    write.add_argument("--seed", type=int)
    write.add_argument("--lexicon", help="Path to a lexicon JSON file")
    write.add_argument("--report", help="Write a JSON change report")
    write.set_defaults(func=_cmd_write)

    build = subparsers.add_parser("build-lexicon", help="Build the ASSET human-rewrite lexicon.")
    build.add_argument("--data-dir")
    build.add_argument("--source-dir", help="Use an existing ASSET directory (offline)")
    build.add_argument("--min-count", type=int, default=2)
    build.add_argument("--force", action="store_true")
    build.add_argument("--export-examples", action="store_true")
    build.set_defaults(func=_cmd_build_lexicon)

    robustness = subparsers.add_parser(
        "robustness", help="Apply RAID attacks or evaluate detector robustness."
    )
    robustness.add_argument("input", nargs="?", help="Input file (default: stdin)")
    robustness.add_argument("--attack", choices=list(RAID_RATES))
    robustness.add_argument("--seed", type=int, default=42)
    robustness.set_defaults(func=_cmd_robustness)

    info = subparsers.add_parser("info", help="Show engine and data status.")
    info.set_defaults(func=_cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())