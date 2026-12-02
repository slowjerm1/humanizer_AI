"""RAID-style adversarial robustness suite.

Implements the black-box, query-free attacks described in

    Dugan et al. (2024). RAID: A Shared Benchmark for Robust Evaluation of
    Machine-Generated Text Detectors. ACL 2024.

These transformations are provided for **defensive evaluation only**: they
let a detector developer measure how much performance degrades under
adversarial perturbation. They are never used by the writing modes.

The paper's paraphrase attack uses DIPPER/T5-11B and its synonym attack uses
BERT. HumaniseAI does not call third-party models, so the synonym attack uses
the ASSET human-rewrite lexicon and the optional local paraphrase attack uses
the deterministic writing engine. All other attacks follow the paper.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from ai_engine import resources
from ai_engine.lexicon import Lexicon, load_lexicon
from ai_engine.transforms import (
    ArticleDeletion,
    CaseSwap,
    HomoglyphAttack,
    LexicalSubstitution,
    MisspellingAttack,
    NumberSwap,
    ParagraphInsertion,
    SpellingConvention,
    Transform,
    TransformResult,
    WhitespaceAttack,
    ZeroWidthSpace,
)

# RAID Table 11: manually reviewed mutation fractions.
RAID_RATES = {
    "alternative_spelling": 1.0,
    "article_deletion": 0.5,
    "homoglyph": 1.0,
    "insert_paragraphs": 0.5,
    "number_swap": 0.5,
    "misspelling": 0.2,
    "synonym": 0.5,
    "upper_lower": 0.05,
    "whitespace": 0.2,
    "zero_width_space": 1.0,
}


def attack_names() -> list[str]:
    return list(RAID_RATES)


def build_attack(
    name: str,
    rate: float | None = None,
    lexicon: Lexicon | None = None,
) -> Transform:
    """Create one RAID attack with its paper-default mutation rate."""
    if name not in RAID_RATES:
        raise KeyError(f"Unknown attack {name!r}. Available: {', '.join(attack_names())}")
    rate = RAID_RATES[name] if rate is None else rate
    lexicon = lexicon or load_lexicon()
    if name == "alternative_spelling":
        return SpellingConvention(resources.us_to_gb_spelling(), rate, "us_to_gb")
    if name == "article_deletion":
        return ArticleDeletion(rate)
    if name == "homoglyph":
        return HomoglyphAttack(resources.homoglyphs(), rate)
    if name == "insert_paragraphs":
        return ParagraphInsertion(rate)
    if name == "number_swap":
        return NumberSwap(rate)
    if name == "misspelling":
        return MisspellingAttack(resources.misspellings(), rate)
    if name == "synonym":
        return LexicalSubstitution(rate, lexicon)
    if name == "upper_lower":
        return CaseSwap(rate)
    if name == "whitespace":
        return WhitespaceAttack(rate)
    if name == "zero_width_space":
        return ZeroWidthSpace(rate)
    raise KeyError(name)


def apply_attack(
    text: str,
    name: str,
    seed: int = 42,
    rate: float | None = None,
    lexicon: Lexicon | None = None,
) -> TransformResult:
    attack = build_attack(name, rate=rate, lexicon=lexicon)
    return attack.apply(text, random.Random(f"{seed}:{attack.name}"))


def apply_all_attacks(
    text: str,
    seed: int = 42,
    rate_overrides: dict[str, float] | None = None,
    lexicon: Lexicon | None = None,
) -> dict[str, TransformResult]:
    overrides = rate_overrides or {}
    return {
        name: apply_attack(text, name, seed=seed, rate=overrides.get(name), lexicon=lexicon)
        for name in attack_names()
    }


def robustness_report(
    text: str,
    score_fn: Callable[[str], float],
    seed: int = 42,
    lexicon: Lexicon | None = None,
) -> dict:
    """Measure a detector's score degradation under every RAID attack.

    ``score_fn`` maps text to an AI-likeness score in [0, 100]. The report
    includes the baseline, each attacked score, and the absolute drop.
    """
    baseline = float(score_fn(text))
    results = apply_all_attacks(text, seed=seed, lexicon=lexicon)
    attacks = []
    for name, result in results.items():
        attacked_score = float(score_fn(result.text))
        attacks.append(
            {
                "attack": name,
                "rate": RAID_RATES[name],
                "baseline_score": round(baseline, 2),
                "attacked_score": round(attacked_score, 2),
                "score_drop": round(baseline - attacked_score, 2),
                "changed_characters": sum(change.count for change in result.changes),
                "sample": result.text[:240],
            }
        )
    drops = [item["score_drop"] for item in attacks]
    return {
        "baseline_score": round(baseline, 2),
        "mean_score_drop": round(sum(drops) / len(drops), 2) if drops else 0.0,
        "max_score_drop": round(max(drops), 2) if drops else 0.0,
        "attacks": attacks,
        "note": (
            "Defensive robustness evaluation only. Synonym and paraphrase attacks "
            "use local data-driven substitutes, not the third-party models in RAID."
        ),
    }