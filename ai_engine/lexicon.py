"""Data pipeline for the ASSET human-rewrite lexicon.

ASSET (Alva-Manchego et al., 2020) contains 2,359 English sentences, each
with ten human-written simplifications covering splitting, compression and
paraphrasing. We align originals with their references and extract lexical
substitutions that people actually make. This is the "right data" for a
writing assistant: human rewrites, not synthetic LLM output.

The dataset is downloaded on demand and is never committed to this
repository. ASSET is released under CC BY-NC 4.0; see README for citation
and licensing details.
"""

from __future__ import annotations

import difflib
import io
import json
import os
import random
import tarfile
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ai_engine import resources
from ai_engine.textutils import sentence_spans, words

ASSET_TARBALL_URL = "https://codeload.github.com/facebookresearch/asset/tar.gz/refs/heads/main"
ASSET_CITATION = (
    "Alva-Manchego et al. (2020), ASSET: A Dataset for Tuning and Evaluation of "
    "Sentence Simplification Models with Multiple Rewriting Transformations, ACL 2020."
)
SPLITS = ("valid", "test")
REFERENCE_COUNT = 10


def data_dir() -> Path:
    return Path(os.environ.get("HUMANISEAI_DATA_DIR", "data")).expanduser()


def lexicon_path(base: Path | None = None) -> Path:
    return (base or data_dir()) / "processed" / "asset_lexicon.json"


def raw_asset_dir(base: Path | None = None) -> Path:
    return (base or data_dir()) / "raw" / "asset"


@dataclass
class Lexicon:
    """Weighted lexical substitution lexicon."""

    substitutions: dict[str, dict[str, int]]
    source: str
    license: str = "CC BY-NC 4.0"

    @property
    def size(self) -> int:
        return len(self.substitutions)

    def candidates(self, word: str) -> dict[str, int]:
        options = self.substitutions.get(word.lower(), {})
        if options:
            return options
        # Learned pairs are stored in their base form; plural and third-person
        # forms ("results", "analyses") would otherwise never match. Re-use the
        # same candidate list so the substitution stays grammatically parallel.
        if word.lower().endswith("s") and len(word) > 4:
            return self.substitutions.get(word.lower()[:-1], {})
        return {}

    def choose(self, word: str, rng: random.Random) -> str | None:
        options = self.candidates(word)
        if not options:
            return None
        population = list(options)
        weights = [max(1, options[item]) for item in population]
        return rng.choices(population, weights=weights, k=1)[0]


def _read_split_file(directory: Path, split: str, suffix: str) -> list[str]:
    path = directory / f"asset.{split}.{suffix}"
    if not path.exists():
        raise FileNotFoundError(f"Missing ASSET file: {path}")
    return path.read_text(encoding="utf-8").splitlines()


def download_asset(base: Path | None = None, timeout: int = 60) -> Path:
    """Download the ASSET dataset from GitHub into ``data/raw/asset``.

    Only the plain-text dataset files are stored; the rest of the upstream
    repository is ignored.
    """
    target = raw_asset_dir(base)
    if all((target / f"asset.{split}.orig").exists() for split in SPLITS):
        return target
    target.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        ASSET_TARBALL_URL, headers={"User-Agent": "HumaniseAI/0.1 (+local research)"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    wanted = {
        f"asset.{split}.{suffix}"
        for split in SPLITS
        for suffix in ["orig"] + [f"simp.{i}" for i in range(REFERENCE_COUNT)]
    }
    found: set[str] = set()
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive.getmembers():
            name = Path(member.name).name
            if not member.isfile() or name not in wanted:
                continue
            if "dataset/" not in member.name:
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            (target / name).write_bytes(extracted.read())
            found.add(name)
    missing = wanted - found
    if missing:
        raise RuntimeError(f"ASSET download incomplete; missing: {sorted(missing)[:5]}")
    return target


def _aligned_pairs(source_tokens: list[str], target_tokens: list[str]) -> list[tuple[str, str]]:
    matcher = difflib.SequenceMatcher(a=source_tokens, b=target_tokens, autojunk=False)
    pairs: list[tuple[str, str]] = []
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag != "replace":
            continue
        if (a2 - a1) == 1 and (b2 - b1) == 1:
            pairs.append((source_tokens[a1], target_tokens[b1]))
    return pairs


def build_asset_lexicon(
    base: Path | None = None,
    source_dir: Path | None = None,
    min_count: int = 2,
    force: bool = False,
) -> Path:
    """Build a weighted substitution lexicon from ASSET alignments."""
    output = lexicon_path(base)
    if output.exists() and not force:
        return output
    source = source_dir or download_asset(base)
    stopwords = resources.stopwords()
    counts: Counter[tuple[str, str]] = Counter()
    split_count = 0
    pair_count = 0
    original_count = 0
    source_words = 0
    target_words = 0

    for split in SPLITS:
        originals = _read_split_file(source, split, "orig")
        references = [
            _read_split_file(source, split, f"simp.{i}") for i in range(REFERENCE_COUNT)
        ]
        for index, original in enumerate(originals):
            original_tokens = [token.lower() for token in words(original)]
            if not original_tokens:
                continue
            original_count += 1
            source_words += len(original_tokens)
            for reference_lines in references:
                if index >= len(reference_lines):
                    continue
                reference = reference_lines[index]
                target_tokens = [token.lower() for token in words(reference)]
                if not target_tokens:
                    continue
                pair_count += 1
                target_words += len(target_tokens)
                if len(sentence_spans(reference)) > len(sentence_spans(original)):
                    split_count += 1
                for left, right in _aligned_pairs(original_tokens, target_tokens):
                    if left == right or len(left) < 3 or len(right) < 3:
                        continue
                    if not left.isalpha() or not right.isalpha():
                        continue
                    if left in stopwords:
                        continue
                    counts[(left, right)] += 1

    substitutions: dict[str, dict[str, int]] = {}
    for (left, right), count in counts.items():
        if count < min_count:
            continue
        substitutions.setdefault(left, {})[right] = count

    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "source": "ASSET (facebookresearch/asset)",
            "citation": ASSET_CITATION,
            "license": "CC BY-NC 4.0",
            "min_count": min_count,
            "aligned_pairs": pair_count,
            "unique_substitutions": len(counts),
            "retained_substitutions": sum(len(v) for v in substitutions.values()),
            "sentence_split_rate": round(split_count / pair_count, 4) if pair_count else 0.0,
            "mean_source_words": round(source_words / original_count, 2) if pair_count else 0.0,
            "mean_reference_words": round(target_words / pair_count, 2) if pair_count else 0.0,
        },
        "substitutions": substitutions,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return output


def _filter_substitutions(
    substitutions: dict[str, dict[str, int]],
    min_count: int | None = None,
    curated: bool = False,
) -> dict[str, dict[str, int]]:
    """Drop dataset pairs that would change meaning or flatten register.

    Bigger datasets are not automatically better: ASSET alignments include
    frequent but unsafe pairs ("significant" -> "large"). Filtering is applied
    to every lexicon, so loading more data can never silently degrade quality.
    """
    from ai_engine import resources
    from ai_engine.wordclass import class_of, compatible
    from ai_engine.words import CLOSED_CLASS_WORDS

    blocklist = resources.lexicon_blocklist()
    blocked_sources = blocklist["sources"]
    blocked_targets = blocklist["targets"]
    if min_count is None:
        min_count = int(blocklist.get("_min_count", 3))
    if curated:
        # Hand-checked pairs ship with their own confidence; the dataset's
        # three-annotator floor exists to reject noisy learned alignments.
        min_count = 1
    filtered: dict[str, dict[str, int]] = {}
    for source, targets in substitutions.items():
        if source.lower() in blocked_sources:
            continue
        kept = {
            target: count
            for target, count in targets.items()
            if target.lower() not in blocked_targets
            and count >= min_count
            # Wrong-synonym filter at load time: a verb is never replaced by an
            # adjective, a noun by a verb, or a plural by a different word
            # class. This is the same rule the rewriter enforces, applied where
            # a bad pair can still be dropped for everyone.
            and compatible(source, target)
            and source.lower() not in CLOSED_CLASS_WORDS
            # Plurals must stay plural ("industries" -> "businesses", never
            # "industry" -> "businesses" or "industries" -> "group"). Restricted
            # to nouns: "numerous" also ends in -s.
            and not (
                class_of(source) == "noun"
                and source.endswith("s")
                and not target.endswith("s")
                and count < 8
            )
        }
        if kept:
            filtered[source] = kept
    return filtered


def load_lexicon(path: str | Path | None = None, use_asset: bool = True) -> Lexicon:
    """Load the ASSET lexicon if available, otherwise the bundled fallback."""
    candidate = Path(path) if path else lexicon_path()
    if use_asset and candidate.exists():
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        substitutions = _filter_substitutions(
            {
                key: {item: int(count) for item, count in values.items()}
                for key, values in payload.get("substitutions", {}).items()
            }
        )
        if substitutions:
            # Curated pairs always win and always apply, even when a learned
            # dataset is present. Datasets add coverage; they never replace the
            # hand-checked map.
            curated_pairs = _filter_substitutions(
                resources.builtin_lexicon(), curated=True
            )
            merged = {**substitutions, **curated_pairs}
            substitutions = merged
        if substitutions:
            meta = payload.get("meta", {})
            return Lexicon(
                substitutions=substitutions,
                source=f"ASSET human rewrites ({candidate})",
                license=str(meta.get("license", "CC BY-NC 4.0")),
            )
    return Lexicon(
        substitutions=_filter_substitutions(resources.builtin_lexicon()),
        source="bundled fallback lexicon (run `humaniseai build-lexicon` for ASSET)",
        license="MIT (bundled); ASSET is CC BY-NC 4.0",
    )


def export_writing_examples(
    base: Path | None = None,
    output: Path | None = None,
    source_dir: Path | None = None,
) -> Path:
    """Export ASSET as JSONL writing-mode examples for future fine-tuning.

    This does not train or call any model. It prepares provenance-rich data
    for the optional local fine-tuning phase described in the architecture.
    """
    source = source_dir or raw_asset_dir(base)
    if not source.exists():
        source = download_asset(base)
    destination = output or (base or data_dir()) / "processed" / "writing_examples.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8") as handle:
        for split in SPLITS:
            originals = _read_split_file(source, split, "orig")
            references = [
                _read_split_file(source, split, f"simp.{i}") for i in range(REFERENCE_COUNT)
            ]
            for index, original in enumerate(originals):
                for ref_index, reference_lines in enumerate(references):
                    if index >= len(reference_lines):
                        continue
                    record = {
                        "example_id": f"asset-{split}-{index}-{ref_index}",
                        "source_text": original,
                        "target_text": reference_lines[index],
                        "mode": "simple",
                        "tone": "simple",
                        "writing_level": "easy",
                        "rewrite_level": "balanced",
                        "language_variant": "american_english",
                        "domain": "general",
                        "source_dataset": "ASSET",
                        "license": "CC BY-NC 4.0",
                        "quality_rating": None,
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
    return destination