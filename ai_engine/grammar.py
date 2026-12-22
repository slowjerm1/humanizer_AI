"""Local grammar and style checking via LanguageTool.

LanguageTool is an open-source proofreader (LGPL). ``language_tool_python`` runs
it as a private local server, so no text leaves the machine and no API key is
needed. It reports real rules - grammar, punctuation, casing, typos and style -
which is a genuine quality signal rather than a hand-waved "grammar: OK".

LanguageTool needs the ``grammar`` extra (``language-tool-python``) plus a JRE.
Without them, or when its server cannot start, the built-in offline proofreader
(:mod:`ai_engine.proofreader`) answers instead, so callers never need to guard.
"""

from __future__ import annotations

import importlib.util
import os
from functools import lru_cache
from typing import Any

from ai_engine import proofreader

DEFAULT_LANGUAGE = os.environ.get("HUMANISEAI_GRAMMAR_LANGUAGE", "en-GB")

# Only mechanics that cannot change meaning are applied automatically. Style,
# clarity and word-choice rules are reported but never rewritten for the user.
SAFE_CATEGORIES = {
    "TYPOS",
    "PUNCTUATION",
    "CASING",
    "TYPOGRAPHY",
    "WHITESPACE",
    "COMPOUNDING",
}

MAX_ISSUES = 45


def grammar_available() -> bool:
    """True when the optional LanguageTool bindings are importable."""
    return importlib.util.find_spec("language_tool_python") is not None


@lru_cache(maxsize=3)
def _tool(language: str):
    import language_tool_python

    return language_tool_python.LanguageTool(language)


def _describe(match) -> dict[str, Any]:
    return {
        "rule_id": getattr(match, "ruleId", ""),
        "message": getattr(match, "message", ""),
        "category": getattr(match, "category", ""),
        "issue_type": getattr(match, "ruleIssueType", ""),
        "offset": int(getattr(match, "offset", 0)),
        "length": int(getattr(match, "errorLength", 0)),
        "context": getattr(match, "context", ""),
        "replacements": list(getattr(match, "replacements", [])[:5]),
    }


def _summary(issues: list[dict[str, Any]]) -> dict[str, Any]:
    categories: dict[str, int] = {}
    for issue in issues:
        key = issue.get("category") or "OTHER"
        categories[key] = categories.get(key, 0) + 1
    return {
        "issue_count": len(issues),
        "categories": categories,
        "issues": issues[:MAX_ISSUES],
    }


def _offline(text: str, language: str | None, note: str) -> dict[str, Any]:
    """The built-in proofreader's findings in the LanguageTool report shape."""
    issues = []
    for issue in proofreader.find_issues(text, language if language in proofreader.DIALECTS else "any"):
        start, end = max(0, issue.offset - 30), min(len(text), issue.end + 30)
        issues.append({
            "rule_id": issue.rule_id,
            "message": issue.message,
            "category": issue.category.upper(),
            "issue_type": issue.severity,
            "offset": issue.offset,
            "length": issue.length,
            "context": " ".join(text[start:end].split()),
            "replacements": issue.replacements[:5],
        })
    return {"available": True, "engine": "offline", "language": language or DEFAULT_LANGUAGE, **_summary(issues), "note": note}


def check_grammar(text: str, language: str | None = None) -> dict[str, Any]:
    """Return real findings for ``text``. Never raises."""
    lang = language or DEFAULT_LANGUAGE
    if not grammar_available():
        return _offline(text, language, "Built-in offline proofreader. LanguageTool adds more rules: "
                                        "pip install 'humaniseai[grammar]' (needs a JRE).")
    if not text.strip():
        return {
            "available": True,
            "language": lang,
            "issue_count": 0,
            "categories": {},
            "issues": [],
            "note": "Empty text.",
        }
    try:
        issues = [_describe(match) for match in _tool(lang).check(text)]
        return {
            "available": True,
            "engine": "languagetool",
            "language": lang,
            **_summary(issues),
            "note": "LanguageTool local server; grammar, punctuation and style rules included.",
        }
    except Exception as exc:  # noqa: BLE001 - a checker failure must never break a request
        return _offline(text, language, f"LanguageTool could not run ({exc}); the built-in proofreader was used.")


def correct(text: str, language: str | None = None, safe_only: bool = True) -> dict[str, Any]:
    """Apply LanguageTool fixes, by default only meaning-safe mechanics.

    ``safe_only`` restricts edits to typos, punctuation, casing, typography and
    whitespace so a grammar pass can never rewrite a user's word choice.
    """
    lang = language or DEFAULT_LANGUAGE
    if not grammar_available():
        fixed, applied = proofreader.correct(text, language if language in proofreader.DIALECTS else "any")
        return {
            "available": True,
            "engine": "offline",
            "language": lang,
            "text": fixed,
            "applied": applied,
            "changed": fixed != text,
            "note": "Only unambiguous fixes were applied (built-in proofreader).",
        }
    if not text.strip():
        return {
            "available": True,
            "language": lang,
            "text": text,
            "applied": 0,
            "changed": False,
            "note": "Empty text.",
        }
    try:
        from language_tool_python.utils import correct as apply_corrections

        matches = _tool(lang).check(text)
        if safe_only:
            matches = [
                match for match in matches if getattr(match, "category", "") in SAFE_CATEGORIES
            ]
        fixed = apply_corrections(text, matches)
        return {
            "available": True,
            "language": lang,
            "text": fixed,
            "applied": len(matches),
            "changed": fixed != text,
            "note": "Only meaning-safe mechanics were applied automatically.",
        }
    except Exception as exc:  # noqa: BLE001 - a fixer failure must never break a request
        return {
            "available": True,
            "language": lang,
            "text": text,
            "applied": 0,
            "changed": False,
            "error": str(exc),
        }
