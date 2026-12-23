"""Rewrite and check: what "Rewrite to Humanize" runs.

1. rewrite with the requested mode and audit the result,
2. while clear problems remain, rewrite again with a mode chosen for them, up to
   the attempt budget,
3. improve each draft with measured edits (:mod:`ai_engine.refiner`) and return
   the safe version that this project's own detector rates lowest.

The reply reports what can be observed: the audit, the edits and the local score
before and after. Other detectors are not consulted and can disagree.
"""

from __future__ import annotations

import difflib
from dataclasses import replace

from ai_engine.adversarial import HumanizerLoop, LearnedLexicon
from ai_engine.config import RewriteLevel, WritingConfig
from ai_engine.grammar import check_grammar
from ai_engine.readiness import readiness_audit
from ai_engine.similarity import semantic_similarity
from backend.app.core.config import settings
from backend.app.schemas.models import CoachRequest
from backend.app.services import writing_service
from backend.app.services.model_service import get_detector, get_engine
from detection_engine.perplexity import compute_perplexity

MAX_ATTEMPTS = 4
TARGET_SCORE = 25.0  # stop looking for a better version below this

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

    # The last draft is not always the best one, and wording picked without looking
    # at the detector rarely moves it. Improve every draft and keep the best.
    config = request.to_write_request(source, request.mode.value).to_config()
    drafts = [attempt["text"] for attempt in attempts]
    if not (writer_info.get("used_local_llm") or writer_info.get("used_cloud_llm")):
        # The rules alone keep most of the meaning when they start from the user's own text.
        thorough = [
            replace(config, seed=config.seed + seed, rewrite_level=RewriteLevel.MAX, extra={**config.extra, "no_added_openers": True})
            for seed in range(2)
        ]
        drafts = [source, *(get_engine().process(source, item).text for item in thorough)]
    loop = HumanizerLoop(get_engine(), detector, LearnedLexicon(settings.storage_dir))
    current, final_score, complete = loop.best_version(source, drafts, config, target=TARGET_SCORE)

    final_audit = readiness_audit(current)
    return {
        "source": {
            "detector_score": round(float(detector.score(source)), 2),
            "readiness": readiness_audit(source),
            "perplexity": compute_perplexity(source, quick=True),
        },
        "final": {
            "text": current,
            "detector_score": final_score,
            "complete": complete,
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
            "The version kept is the one this app's own detector rates lowest. Other detectors were not checked and can disagree.",
            "A lower score does not show who wrote the text. Read the result before you use it.",
            *([] if complete else ["The text is long, so not every sentence was improved in the time allowed. Rewrite it in parts for a better result."]),
            "Facts, numbers, citations and quotes are preserved; nothing is invented.",
            "Semantic similarity measures wording drift between the source and the result, not factual accuracy.",
            "Perplexity and grammar figures come from local open-source models and are advisory, not verdicts.",
            f"Attempt budget: {limit} (configured max {MAX_ATTEMPTS}).",
        ],
        "settings": {"rewrite_level": request.rewrite_level.value},
    }


def follow_up_mode(mode: str, level: RewriteLevel = RewriteLevel.BALANCED) -> WritingConfig:
    return WritingConfig(mode=mode, rewrite_level=level)
