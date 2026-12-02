"""Rewrite-and-verify: the human-in-the-loop loop competitors call "auto-fix".

The loop is deliberately evidence-based and bounded:

1. rewrite with the requested mode,
2. re-audit the result,
3. if high-severity findings remain, rewrite again with a mode chosen for the
   remaining problem,
4. stop when the audit is clean, the text stops changing, or the attempt budget
   runs out.

Each attempt reports *observable* properties (formulaic phrases, rhythm, edits
applied), never a promise that a third-party detector will report a given score.
Detector-style scores are optional context, not an optimisation target.
"""

from __future__ import annotations

import difflib

from ai_engine.config import RewriteLevel, WritingConfig
from ai_engine.grammar import grammar_report
from ai_engine.readiness import readiness_audit
from backend.app.schemas.models import CoachRequest
from backend.app.services import writing_service
from backend.app.services.model_service import get_detector

MAX_ATTEMPTS = 4

# QuillBot-style tone presets: one click, a named target voice.
TONE_PRESETS = {
    "academic": {
        "mode": "academic",
        "label": "Academic",
        "summary": "Scholarly register; terminology, citations and hedges kept.",
    },
    "formal": {
        "mode": "formal",
        "label": "Formal",
        "summary": "Impersonal, precise professional prose.",
    },
    "simple": {
        "mode": "simple",
        "label": "Simple",
        "summary": "Shorter sentences and everyday vocabulary.",
    },
    "casual": {
        "mode": "informal",
        "label": "Casual",
        "summary": "Conversational voice with natural contractions.",
    },
    "natural": {
        "mode": "human_written",
        "label": "Natural",
        "summary": "Removes formulaic phrasing and varies rhythm.",
    },
    "concise": {
        "mode": "shorten",
        "label": "Concise",
        "summary": "Cuts filler and padding without losing claims.",
    },
    "expanded": {
        "mode": "expand",
        "label": "Expanded",
        "summary": "Adds connectives and clarifying context.",
    },
}

# Which mode to try when a particular problem survives the first pass.
FOLLOW_UP = {
    "formulaic_phrases": "human_written",
    "template_openers": "human_written",
    "uniform_rhythm": "human_written",
    "very_long_sentences": "simple",
    "elevated_vocabulary": "simple",
    "hedging": "shorten",
    "no_contractions": "informal",
    "repetition": "paraphrase",
}


def _issues(audit: dict, min_severity: str = "medium") -> list[str]:
    order = {"high": 0, "medium": 1, "low": 2}
    limit = order[min_severity]
    return [finding["key"] for finding in audit["findings"] if order[finding["severity"]] <= limit]


def _similarity(source: str, candidate: str) -> float:
    return round(difflib.SequenceMatcher(None, source, candidate).ratio() * 100, 1)


def coach(request: CoachRequest, pinned_mode: bool = False) -> dict:
    detector = get_detector()
    source = request.text
    limit = max(1, min(MAX_ATTEMPTS, request.max_attempts))
    attempts: list[dict] = []
    current = source
    mode = request.mode.value
    stop_reason = "attempt_budget_exhausted"

    for index in range(limit):
        payload = request.to_write_request(current, mode)
        result = writing_service.write(payload)
        candidate = result["text"]
        audit = readiness_audit(candidate)
        detector_score = round(float(detector.score(candidate)), 2)
        attempts.append(
            {
                "attempt": index + 1,
                "mode": mode,
                "text": candidate,
                "similarity_to_source": _similarity(source, candidate),
                "summary": result["quality"]["summary"],
                "readiness": {
                    "high_count": audit["high_count"],
                    "findings": [finding["key"] for finding in audit["findings"]],
                },
                "detector_score": detector_score,
            }
        )
        if candidate == current:
            stop_reason = "no_change"
            break
        current = candidate
        remaining = _issues(audit, request.min_severity)
        if not remaining and audit["high_count"] == 0:
            stop_reason = "clean"
            break
        # Pick a follow-up mode for the most severe remaining problem.
        next_mode = None
        if pinned_mode and mode == request.mode.value:
            # Same voice again: a preset must keep its promise.
            stop_reason = "clean_enough" if not remaining else "no_further_action"
            break
        for key in remaining:
            suggestion = FOLLOW_UP.get(key)
            if suggestion and suggestion != mode:
                next_mode = suggestion
                break
        if not next_mode:
            stop_reason = "no_further_action"
            break
        mode = next_mode
    else:
        pass

    final_audit = readiness_audit(current)
    grammar_before = grammar_report(source)
    grammar_after = grammar_report(current)
    return {
        "source": {
            "detector_score": round(float(detector.score(source)), 2),
            "readiness": readiness_audit(source),
        },
        "final": {
            "text": current,
            "detector_score": round(float(detector.score(current)), 2),
            "readiness": final_audit,
            "similarity_to_source": _similarity(source, current),
        },
        "attempts": attempts,
        "stop_reason": stop_reason,
        "grammar": {
            "before": grammar_before["issue_count"],
            "after": grammar_after["issue_count"],
            "remaining": grammar_after["issues"][:10],
        },
        "caveats": [
            "Detector-style scores are local heuristic estimates; other tools will disagree.",
            "The goal is natural, accurate prose, not a particular score from a particular product.",
            "Facts, numbers, citations and quotes are preserved; nothing is invented.",
            f"Attempt budget: {limit} (configured max {MAX_ATTEMPTS}).",
        ],
        "settings": {"rewrite_level": request.rewrite_level.value},
    }


def follow_up_mode(mode: str, level: RewriteLevel = RewriteLevel.BALANCED) -> WritingConfig:
    return WritingConfig(mode=mode, rewrite_level=level)


def tone_presets() -> list[dict]:
    """Every named preset, with the mode it maps to."""
    return [
        {"key": key, **value}
        for key, value in TONE_PRESETS.items()
    ]


def retone(text: str, preset: str, max_attempts: int = 2, rewrite_level: RewriteLevel = RewriteLevel.BALANCED) -> dict:
    """Rewrite to a named voice, then verify grammar and the readiness audit.

    The preset's own mode is pinned: when the loop wants a follow-up it re-runs
    the *same* voice at higher intensity instead of drifting into another one.
    Otherwise "Academic" could quietly become "Simple" halfway through.
    """
    if preset not in TONE_PRESETS:
        raise KeyError(preset)
    mode = TONE_PRESETS[preset]["mode"]
    result = coach(
        CoachRequest(
            text=text,
            mode=mode,
            rewrite_level=rewrite_level,
            max_attempts=max_attempts,
        ),
        pinned_mode=True,
    )
    result["preset"] = {"key": preset, **TONE_PRESETS[preset]}
    return result
