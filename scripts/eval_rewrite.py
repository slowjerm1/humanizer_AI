"""Measured rewrite-quality evaluation.

Run before and after a change to answer one question with numbers instead of
opinions: does the rewriter damage the text?

    python scripts/eval_rewrite.py            # summary table
    python scripts/eval_rewrite.py --verbose  # with per-sample output

Every metric is computed from the engine's own output:

``aiisms``      formulaic AI phrases still present per 100 words (lower is better)
``class``       share of substitutions whose word class changed, e.g. a verb
                replaced by an adjective ("enhance" -> "better") (lower is better)
``grammar``     grammar defects found by ai_engine.grammar (lower is better)
``facts``       numbers/citations/names lost (must be 0)
``cap``         sentences starting lowercase or with a doubled word (must be 0)
``flesch``      readability change, informational
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_engine.config import WritingConfig  # noqa: E402
from ai_engine.grammar import grammar_report  # noqa: E402
from ai_engine.textutils import words  # noqa: E402
from ai_engine.wordclass import class_of  # noqa: E402

SAMPLES: dict[str, str] = {
    "business_ai": (
        "Artificial intelligence has transformed numerous industries in recent years. It is important "
        "to note that organizations that utilize AI technologies can significantly enhance operational "
        "efficiency. Furthermore, AI systems have the ability to analyze copious amounts of data in "
        "order to facilitate informed decision making. Moreover, these technologies play a crucial role "
        "in mitigating risks and optimizing resource allocation. In conclusion, the implementation of "
        "AI solutions represents a paradigm shift in modern business practices."
    ),
    "academic_climate": (
        "Climate change is one of the most pressing challenges facing the world today. It refers to "
        "long-term changes in temperature, rainfall, wind patterns, and other elements of the Earth's "
        "climate system. Although climate change can occur naturally, scientific evidence indicates "
        "that human activities, especially the burning of fossil fuels, have accelerated global "
        "warming. Furthermore, it is important to note that mitigation strategies play a crucial role "
        "in addressing these impacts. In conclusion, the evidence demonstrates that coordinated action "
        "is essential."
    ),
    "education": (
        "It is worth noting that technology has become an integral part of modern education. Numerous "
        "studies have demonstrated that digital tools can facilitate student engagement and enhance "
        "learning outcomes. However, it is important to acknowledge that the implementation of such "
        "tools requires adequate training and infrastructure. Additionally, educators must utilize "
        "these technologies in a manner that complements traditional instruction. In summary, a "
        "balanced approach is essential for maximizing the benefits of educational technology."
    ),
    "health": (
        "Physical activity plays a pivotal role in maintaining overall health and well-being. Regular "
        "exercise has been shown to reduce the risk of numerous chronic diseases, including "
        "cardiovascular disease and type 2 diabetes. Moreover, physical activity has the ability to "
        "improve mental health by reducing symptoms of anxiety and depression. It is therefore "
        "imperative that individuals incorporate at least 150 minutes of moderate exercise into their "
        "weekly routines. In order to achieve this goal, healthcare providers should counsel patients "
        "on the benefits of an active lifestyle."
    ),
    "policy": (
        "The implementation of renewable energy policies has the potential to significantly reduce "
        "carbon emissions. It is important to note that governments must utilize a combination of "
        "incentives and regulations in order to facilitate the transition. Furthermore, stakeholders "
        "should be engaged throughout the process to ensure that policies address the needs of "
        "affected communities. In addition, robust monitoring mechanisms play a crucial role in "
        "maintaining accountability. In conclusion, a comprehensive approach is essential."
    ),
    "marketing": (
        "In today's fast-paced digital landscape, businesses must leverage data-driven strategies in "
        "order to remain competitive. It is crucial to understand that customer engagement plays a "
        "pivotal role in driving revenue growth. Furthermore, organizations that utilize analytics "
        "tools can gain valuable insights into consumer behaviour. Moreover, personalization has the "
        "ability to enhance the customer experience significantly. Ultimately, a comprehensive "
        "approach is essential for achieving sustainable growth."
    ),
    "grammar_seeds": (
        "A important issue is that the the report were delayed. Their is alot of informations in the "
        "appendix, and it dont include the figures. These strategy has a practise that effects the "
        "outcome, but less people notice it. Its a problem that the data was analysed incorrect."
    ),
    "citations": (
        "Smith (2020) argues that urban green space reduces heat exposure. It is important to note "
        "that 47% of respondents reported improved well-being, although Jones et al. (2021) found no "
        "significant effect in colder climates. Furthermore, the WHO recommends at least 9 m² of "
        "green space per capita. In conclusion, these findings have important implications for policy."
    ),
}

AIISM_RE = re.compile(
    r"it is (?:important|worth|essential|imperative|crucial) to (?:note|acknowledge|understand)|"
    r"\bplay(?:s|ed)? a (?:crucial|pivotal|vital|significant|key) role\b|"
    r"\b(?:furthermore|moreover|additionally|in conclusion|in summary|ultimately)\b|"
    r"\b(?:utilize|utilise|utilizing|leverage)\b|"
    r"\bhas the ability to\b|\bparadigm shift\b|\bin order to\b|"
    r"\bcomprehensive approach\b|\bfacilitate\b|\bcopious\b",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"(?<![\w])[-+]?\d+(?:[.,]\d+)*%?(?![\w])")
CAPITAL_RE = re.compile(r"(?:^|[.!?]\s+)([a-z])")
DOUBLE_WORD_RE = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE)


def _aiism_density(text: str) -> float:
    count = len(AIISM_RE.findall(text))
    size = max(1, len(words(text)))
    return 100.0 * count / size


def _class_conflicts(changes: list[dict]) -> tuple[int, int]:
    checked = 0
    conflicts = 0
    for change in changes:
        source = (change.get("source") or "").strip().lower()
        target = (change.get("target") or "").strip().lower()
        if not source or not target or " " in source or " " in target:
            continue
        source_class = class_of(source)
        target_class = class_of(target)
        if not source_class or not target_class:
            continue
        checked += 1
        if source_class != target_class:
            conflicts += 1
    return conflicts, checked


def evaluate(mode: str, verbose: bool) -> dict:
    from ai_engine.engine import build_engine

    engine = build_engine()
    totals = {
        "aiisms_before": 0.0,
        "aiisms_after": 0.0,
        "class_conflicts": 0,
        "class_checked": 0,
        "grammar_before": 0,
        "grammar_after": 0,
        "facts_lost": 0,
        "cap_after": 0,
        "flesch_before": 0.0,
        "flesch_after": 0.0,
        "samples": 0,
    }
    for name, text in SAMPLES.items():
        result = engine.process(text, WritingConfig(mode=mode))
        after = result.text
        changes = [change.__dict__ if hasattr(change, "__dict__") else change for change in result.changes]
        conflicts, checked = _class_conflicts(changes)
        before_report = grammar_report(text)
        after_report = grammar_report(after)
        numbers_before = sorted(NUMBER_RE.findall(text))
        numbers_after = sorted(NUMBER_RE.findall(after))
        lost = len(set(numbers_before) - set(numbers_after))
        caps = len(CAPITAL_RE.findall(after)) + len(DOUBLE_WORD_RE.findall(after))

        totals["samples"] += 1
        totals["aiisms_before"] += _aiism_density(text)
        totals["aiisms_after"] += _aiism_density(after)
        totals["class_conflicts"] += conflicts
        totals["class_checked"] += checked
        totals["grammar_before"] += before_report["issue_count"]
        totals["grammar_after"] += after_report["issue_count"]
        totals["facts_lost"] += lost
        totals["cap_after"] += caps
        totals["flesch_before"] += before_report["flesch"]
        totals["flesch_after"] += after_report["flesch"]

        if verbose:
            print(f"\n=== {name} [{mode}]")
            print(f"  ai-isms/100w {_aiism_density(text):.2f} -> {_aiism_density(after):.2f}")
            print(f"  grammar {before_report['issue_count']} -> {after_report['issue_count']}")
            print(f"  class conflicts {conflicts}/{checked}")
            print(f"  numbers lost {lost}")
            print(f"  out: {after}")

    count = max(1, totals["samples"])
    return {
        "mode": mode,
        "aiisms_per_100w_before": round(totals["aiisms_before"] / count, 2),
        "aiisms_per_100w_after": round(totals["aiisms_after"] / count, 2),
        "class_conflict_rate": round(
            100 * totals["class_conflicts"] / totals["class_checked"], 1
        ) if totals["class_checked"] else 0.0,
        "class_pairs_checked": totals["class_checked"],
        "grammar_issues_before": totals["grammar_before"],
        "grammar_issues_after": totals["grammar_after"],
        "facts_lost": totals["facts_lost"],
        "broken_sentence_starts": totals["cap_after"],
        "flesch_before": round(totals["flesch_before"] / count, 1),
        "flesch_after": round(totals["flesch_after"] / count, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--modes",
        default="human_written,academic,formal,simple,informal,paraphrase",
    )
    args = parser.parse_args()
    rows = [evaluate(mode.strip(), args.verbose) for mode in args.modes.split(",")]
    header = (
        f"{'mode':<14}{'aiisms/100w':>22}{'class conf':>12}{'grammar':>10}"
        f"{'facts':>7}{'bad starts':>11}{'flesch':>14}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['mode']:<14}"
            f"{row['aiisms_per_100w_before']:>9.2f} -> {row['aiisms_per_100w_after']:<8.2f}"
            f"{row['class_conflict_rate']:>11.1f}%"
            f"{row['grammar_issues_before']:>5}->{row['grammar_issues_after']:<4}"
            f"{row['facts_lost']:>7}"
            f"{row['broken_sentence_starts']:>11}"
            f"{row['flesch_before']:>7.1f}->{row['flesch_after']:<6.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
