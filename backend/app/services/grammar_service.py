"""Grammar checking and correcting endpoints' service layer."""

from __future__ import annotations

from ai_engine.grammar import correct_grammar, grammar_report
from ai_engine.quality import quality_check
from ai_engine.readiness import readiness_audit


def check(text: str) -> dict:
    report = grammar_report(text)
    report["readiness"] = readiness_audit(text)
    return report


def fix(text: str) -> dict:
    """Return the corrected text plus every repair, with before/after counts."""
    corrected, applied = correct_grammar(text)
    before = grammar_report(text)
    after = grammar_report(corrected)
    return {
        "text": corrected,
        "applied": applied,
        "before": {
            "issue_count": before["issue_count"],
            "per_100_words": before["per_100_words"],
            "flesch": before["flesch"],
        },
        "after": {
            "issue_count": after["issue_count"],
            "per_100_words": after["per_100_words"],
            "flesch": after["flesch"],
        },
        "remaining": after["issues"],
        "quality": quality_check(text, corrected)["summary"],
        "note": (
            "Only unambiguous repairs are applied. Agreement or word choice that "
            "needs interpretation is reported, never guessed."
        ),
    }
