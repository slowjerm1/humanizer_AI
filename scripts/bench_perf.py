"""Micro-benchmark for cold vs cached writing, detection and extraction.

Run from the repository root:

    python scripts/bench_perf.py --chars 28000 --repeats 5

Numbers come from a temporary database and storage directory, so running the
script never touches real history.
"""

from __future__ import annotations

import argparse
import os
import statistics
import tempfile
import time
from pathlib import Path


def _bootstrap(tmp: Path) -> None:
    os.environ["HUMANISEAI_STORAGE_DIR"] = str(tmp)
    os.environ["HUMANISEAI_DATABASE"] = str(tmp / "bench.db")
    os.environ["HUMANISEAI_DATA_DIR"] = str(tmp / "data")
    os.environ["HUMANISEAI_MODEL_DIR"] = str(tmp / "models")


def _sample(chars: int) -> str:
    sentence = (
        "Artificial intelligence has revolutionized the landscape of modern education. "
        "It is important to note that students can now access personalized materials. "
        "Moreover, educators leverage data-driven insights to improve outcomes. "
    )
    return (sentence * (chars // len(sentence) + 1))[:chars]


def _measure(call, repeats: int) -> tuple[float, float]:
    start = time.perf_counter()
    call()
    cold = (time.perf_counter() - start) * 1000
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        samples.append((time.perf_counter() - start) * 1000)
    return cold, statistics.median(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chars", type=int, default=28_000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="humaniseai-bench-") as tmp:
        _bootstrap(Path(tmp))

        from backend.app.database import db
        from backend.app.schemas.models import DetectRequest, WriteRequest
        from backend.app.services import detection_service, writing_service

        db.init_db()
        text = _sample(args.chars)
        cases = {
            "detect": lambda: detection_service.analyse(
                DetectRequest(text=text, include_sentences=True, include_paragraphs=True)
            ),
            "write": lambda: writing_service.write(WriteRequest(text=text, mode="standard")),
        }
        print(f"{len(text):,} characters, median of {args.repeats} cached runs")
        print(f"{'operation':8s} {'cold ms':>10s} {'cached ms':>10s} {'speedup':>9s}")
        for name, call in cases.items():
            cold, warm = _measure(call, args.repeats)
            print(f"{name:8s} {cold:10.2f} {warm:10.2f} {cold / warm:8.1f}x")
        print()
        print("database:", db.database_stats())
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
