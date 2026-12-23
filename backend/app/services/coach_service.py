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
from ai_engine.grammar import check_grammar
from ai_engine.readiness import readiness_audit
from ai_engine.similarity import semantic_similarity
from backend.app.schemas.models import CoachRequest
from backend.app.services import writing_service
from backend.app.services.model_service import get_detector
from detection_engine.perplexity import compute_perplexity

MAX_ATTEMPTS = 4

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


def _grammar_block(text: str) -> dict:
    """A compact grammar summary; full rule details are trimmed for transport."""
    report = check_grammar(text)
    return {
        "available": report.get("available", False),
        "language": report.get("language"),
        "issue_count": report.get("issue_count", 0),
        "categories": report.get("categories", {}),
        "issues": report.get("issues", [])[:8],
        "note": report.get("note"),
        **({"error": report["error"]} if report.get("error") else {}),
    }


def _writer_info(result: dict) -> dict:
    """The engine/provider/model that actually produced a rewrite."""
    return {
        "engine": result.get("engine"),
        "provider": result.get("provider"),
        "model": result.get("llm_model"),
        "used_cloud_llm": bool(result.get("used_cloud_llm")),
        "used_local_llm": bool(result.get("used_local_llm")),
    }


def coach(request: CoachRequest) -> dict:
    detector = get_detector()
    source = request.text
    limit = max(1, min(MAX_ATTEMPTS, request.max_attempts))
    attempts: list[dict] = []
    current = source
    mode = request.mode.value
    stop_reason = "attempt_budget_exhausted"
    writer_info: dict = {}

    for index in range(limit):
        payload = request.to_write_request(current, mode)
        result = writing_service.write(payload)
        writer_info = _writer_info(result)
        candidate = result["text"]
        audit = readiness_audit(candidate)
        detector_score = round(float(detector.score(candidate)), 2)
        attempts.append(
            {
                "attempt": index + 1,
                "mode": mode,
                "text": candidate,
                "similarity_to_source": _similarity(source, candidate),
                "semantic": semantic_similarity(source, candidate),
                "grammar": _grammar_block(candidate),
                "summary": result["quality"]["summary"],
                "readiness": {
                    "high_count": audit["high_count"],
                    "findings": [finding["key"] for finding in audit["findings"]],
                },
                "detector_score": detector_score,
                "writer": writer_info,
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
    return {
        "source": {
            "detector_score": round(float(detector.score(source)), 2),
            "readiness": readiness_audit(source),
            "perplexity": compute_perplexity(source, quick=True),
        },
        "final": {
            "text": current,
            "detector_score": round(float(detector.score(current)), 2),
            "readiness": final_audit,
            "similarity_to_source": _similarity(source, current),
            "semantic": semantic_similarity(source, current),
            "grammar": _grammar_block(current),
            "perplexity": compute_perplexity(current, quick=True),
        },
        "attempts": attempts,
        "writer": writer_info,
        "stop_reason": stop_reason,
        "caveats": [
            "Detector-style scores are local heuristic estimates; other tools will disagree.",
            "The goal is natural, accurate prose, not a particular score from a particular product.",
            "Facts, numbers, citations and quotes are preserved; nothing is invented.",
            "Semantic similarity measures wording drift between the source and the result, not factual accuracy.",
            "Perplexity and grammar figures come from local open-source models and are advisory, not verdicts.",
            f"Attempt budget: {limit} (configured max {MAX_ATTEMPTS}).",
        ],
        "settings": {"rewrite_level": request.rewrite_level.value},
    }


def follow_up_mode(mode: str, level: RewriteLevel = RewriteLevel.BALANCED) -> WritingConfig:
    return WritingConfig(mode=mode, rewrite_level=level)
