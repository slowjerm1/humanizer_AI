#!/usr/bin/env python3
"""Train the optional local detection classifier from a labelled CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from detection_engine.classifier import train_from_csv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV with text and label columns")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metadata = train_from_csv(
        args.csv,
        text_column=args.text_column,
        label_column=args.label_column,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())