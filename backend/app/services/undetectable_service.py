"""Best-of-N detector-scored humanisation (the ``/undetectable`` loop).

The heavy lifting lives in :class:`ai_engine.adversarial.HumanizerLoop`, which
rewrites the text, re-scores each candidate with the local detector and keeps
the lowest-AI candidate that still passes the quality and meaning-preservation
gates. This module only adapts it to the API request/response shapes and wires
the on-disk learned lexicon so the loop benefits from accepted pairs.
"""

from __future__ import annotations

from dataclasses import asdict

from ai_engine.adversarial import HumanizerLoop, LearnedLexicon
from backend.app.core.config import settings
from backend.app.schemas.models import UndetectableRequest
from backend.app.services.model_service import get_detector, get_engine


def humanize_undetectable(request: UndetectableRequest) -> dict:
    """Rewrite until the local detector reads the text as human, within budget.

    The result quotes the AI probability before and after, every attempt that
    was tried (with its score and quality status), the stop reason, and the
    substitutions learned from accepted pairs that were applied. Candidates that
    would damage the meaning are rejected rather than adopted, so the reported
    score never comes at the cost of the text's accuracy.
    """
    loop = HumanizerLoop(
        engine=get_engine(),
        detector=get_detector(),
        learned=LearnedLexicon(settings.storage_dir),
    )
    result = loop.humanize_until_human(
        request.text,
        config=request.to_config(),
        target_ai_probability=request.target_ai_probability,
        max_attempts=request.max_attempts,
    )
    return asdict(result)
