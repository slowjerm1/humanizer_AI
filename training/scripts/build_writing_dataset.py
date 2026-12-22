#!/usr/bin/env python3
"""Export ASSET as provenance-rich writing-mode JSONL examples."""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_engine.lexicon import data_dir, export_writing_examples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    destination = export_writing_examples(args.data_dir or data_dir(), args.output)
    print(f"Writing examples written to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())