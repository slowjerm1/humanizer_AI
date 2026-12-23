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


def _cmd_detect(args: argparse.Namespace) -> int:
    from detection_engine.reports import save_report
    from detection_engine.service import DetectionService

    text = _read_input(args.input)
    service = DetectionService()
    report = service.analyse(text)
    print(f"Report:    {report['report_id']}")
    print(f"Score:     {report['score']:.1f}% — {report['category']}")
    print(f"Confidence:{report['uncertainty']['confidence']:>8} "
          f"(band {report['uncertainty']['lower_bound']}–{report['uncertainty']['upper_bound']})")
    print(f"Words:     {report['metadata']['word_count']}")
    if args.output_dir:
        paths = save_report(report, args.output_dir)
        print(f"JSON:      {paths['json']}")
        print(f"HTML:      {paths['html']}")
    if args.json:
        print(json.dumps(report, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from ai_engine.evaluation import evaluate_modes

    modes = None
    if args.modes:
        modes = [WritingMode(item.strip()) for item in args.modes.split(",") if item.strip()]
    engine = build_engine(load_lexicon())
    result = evaluate_modes(engine, _read_input(args.input), modes)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    header = f"{'mode':16s} {'words':>6s} {'avg sent':>9s} {'readability':>12s} {'AI phrases':>11s} {'warnings':>9s}"
    print(header)
    print("-" * len(header))
    for mode in result["modes"]:
        metrics = mode["metrics"]
        print(
            f"{mode['mode']:16s} {metrics['word_count']:6.0f} "
            f"{metrics['avg_sentence_length']:9.1f} {metrics['flesch_reading_ease']:12.1f} "
            f"{metrics['ai_phrase_density']:11.2f} {mode['quality']['warnings']:9d}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit("Serving requires uvicorn: pip install uvicorn") from exc
    uvicorn.run("backend.app.main:app", host=args.host, port=args.port, reload=args.reload)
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


def _cmd_storage(args: argparse.Namespace) -> int:
    from backend.app.core.config import settings
    from backend.app.database import db
    from backend.app.services import cache_service

    settings.ensure_directories()
    db.init_db()
    if args.clear_cache:
        removed = cache_service.clear(args.namespace)
        print(f"Cleared {removed} cache entries")
    if args.optimize:
        print(json.dumps(db.optimize(), indent=2))
        pruned = cache_service.prune()
        if pruned:
            print(f"Pruned {pruned} cache entries")
    status = {
        "database": db.database_stats(),
        "cache": cache_service.stats(),
    }
    if args.json:
        print(json.dumps(status, indent=2))
    else:
        database = status["database"]
        cache = status["cache"]
        print(f"Database: {database['path']} ({database['size_bytes']} bytes, "
              f"{database['journal_mode']})")
        print(f"Cache: {cache['entries']} entries, {cache['bytes']} bytes, "
              f"{cache['hits']} hits")
        for name, item in cache["namespaces"].items():
            print(f"  {name:12s} {item['entries']:5d} entries  "
                  f"{item['bytes']:9d} bytes  {item['hits']:5d} hits")
    return 0


def _cmd_detectors(args: argparse.Namespace) -> int:
    from detection_engine import perplexity, providers
    from detection_engine.model_store import download, downloaded, explain_error
    from detection_engine.service import DetectionService

    service = DetectionService()
    print(f"Built-in detector: {service.model_version}")
    if not providers.hf_installed():
        print("Larger models:     not installed. Run: pip install -e '.[hf]'")
        return 0
    failed = False
    names = [providers.DEFAULT_HF_MODEL, perplexity.DEFAULT_PERPLEXITY_MODEL]
    smaller = perplexity.SMALLER_MODEL.get(names[1])
    for name in [*names, *([smaller] if smaller else [])]:
        if args.download and not downloaded(name):
            print(f"Downloading {name} ...", flush=True)
            try:
                download(name)
            except Exception as exc:  # noqa: BLE001 - report and try the next model
                print(f"  {explain_error(exc, name)}")
                failed = True
                continue
        print(f"{name}: {'ready' if downloaded(name) else 'not downloaded (use --download)'}")
    return int(failed)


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

    detect = subparsers.add_parser("detect", help="Analyse text for AI-like characteristics.")
    detect.add_argument("input", nargs="?", help="Input file (default: stdin)")
    detect.add_argument("--output-dir", help="Write JSON and HTML reports to this directory")
    detect.add_argument("--json", action="store_true", help="Print the full JSON report")
    detect.set_defaults(func=_cmd_detect)

    evaluate = subparsers.add_parser(
        "evaluate", help="Compare writing modes on quality and preservation metrics."
    )
    evaluate.add_argument("input", nargs="?", help="Input file (default: stdin)")
    evaluate.add_argument("--modes", help="Comma-separated modes (default: five core modes)")
    evaluate.add_argument("--json", action="store_true", help="Print the full JSON result")
    evaluate.set_defaults(func=_cmd_evaluate)

    serve = subparsers.add_parser("serve", help="Run the local web application.")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=_cmd_serve)

    storage = subparsers.add_parser(
        "storage", help="Inspect local storage, manage cache and optimise SQLite."
    )
    storage.add_argument("--clear-cache", action="store_true", help="Remove cached payloads")
    storage.add_argument("--namespace", help="Restrict cache clearing to one namespace")
    storage.add_argument("--optimize", action="store_true", help="Run SQLite maintenance")
    storage.add_argument("--json", action="store_true", help="Print full JSON status")
    storage.set_defaults(func=_cmd_storage)

    robustness = subparsers.add_parser(
        "robustness", help="Apply RAID attacks or evaluate detector robustness."
    )
    robustness.add_argument("input", nargs="?", help="Input file (default: stdin)")
    robustness.add_argument("--attack", choices=list(RAID_RATES))
    robustness.add_argument("--seed", type=int, default=42)
    robustness.set_defaults(func=_cmd_robustness)

    detectors = subparsers.add_parser("detectors", help="Show the detector models, or download the optional ones.")
    detectors.add_argument("--download", action="store_true", help="Download the optional Hugging Face models now")
    detectors.set_defaults(func=_cmd_detectors)

    info = subparsers.add_parser("info", help="Show engine and data status.")
    info.set_defaults(func=_cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())