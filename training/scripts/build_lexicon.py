#!/usr/bin/env python3
"""Build the ASSET human-rewrite lexicon and optional writing examples."""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_engine.lexicon import build_asset_lexicon, data_dir, export_writing_examples, load_lexicon


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--source-dir", type=Path, default=None, help="Offline ASSET directory")
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--export-examples", action="store_true")
    args = parser.parse_args()
    base = args.data_dir or data_dir()
    output = build_asset_lexicon(
        base=base,
        source_dir=args.source_dir,
        min_count=args.min_count,
        force=args.force,
    )
    lexicon = load_lexicon(output)
    print(f"Lexicon: {output} ({lexicon.size} source words)")
    if args.export_examples:
        destination = export_writing_examples(base)
        print(f"Writing examples: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())