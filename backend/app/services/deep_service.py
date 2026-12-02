"""Deep Humanize: optional sentence-level rewriting with a local LLM.

The deterministic engine is the product's core and stays the default. This
module adds a second, *opt-in* path for the cases where a transformation map
cannot help — text that needs restructuring rather than substitution.

Design decisions that matter, and why:

**Sentence-level, not document-level.** A 7B local model asked to rewrite 400
words will paraphrase the parts that were already fine and quietly drop a
clause. Asked to rewrite one sentence with the neighbours as context, it either
does that sentence well or it fails a check that is cheap to run.

**Only the sentences that need it.** Sending every sentence wastes minutes of
local inference on text the detector already scores as human. Sentences are
scored individually, and only those at or above a threshold are sent. The
selection is returned to the caller so the user can see exactly which sentences
were touched — no silent bulk rewrite.

**The engine's output is the floor.** A candidate is only accepted if it passes
the same preservation checks the deterministic path is held to: the same
numbers, the same citation markers, the same named entities, one sentence in
and one sentence out, and no new AI-register vocabulary added. A candidate that
fails is discarded and the engine's own rewrite of that sentence is kept.

**No claim about detectors.** Scores here are the project's own local estimate.
Nothing in this module promises what a third-party detector will report.
"""

from __future__ import annotations

import difflib
import re

from ai_engine.grammar import grammar_report
from ai_engine.textutils import sentence_spans, words
from backend.app.core.config import settings
from backend.app.services import llm_prompts
from backend.app.services.llm_backends import LLMBackend, LLMUnavailable, get_backend

# Sentences below this many words are too small to improve safely: a two-word
# sentence has nothing to restructure and everything to lose.
MIN_WORDS = 5

# How far a rewrite may drift in length before it is considered a different
# sentence rather than a rewritten one.
MAX_GROWTH = 1.45
MIN_SHRINK = 0.55

NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)*%?")
CITATION_PATTERN = re.compile(
    r"\([A-Z][A-Za-z&.\-\s]+,?\s*\d{4}[a-z]?(?:,\s*p{1,2}\.\s*\d+)?\)"
    r"|\[\d+(?:[-,]\s*\d+)*\]"
)
CAPITALISED = re.compile(r"\b[A-Z][a-z]{2,}\b")


def _scorer():
    """Lazily import the detector so a missing model never breaks imports."""
    from detection_engine.service import DetectionService

    return DetectionService()


def _snippet(text: str, width: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"


def _numbers(text: str) -> set[str]:
    return set(NUMBER_PATTERN.findall(text))


def _citations(text: str) -> set[str]:
    return {"".join(match.split()) for match in CITATION_PATTERN.findall(text)}


def _names(text: str) -> set[str]:
    """Proper nouns: capitalised words the dictionary does not know.

    A capitalised word at the start of a sentence is ambiguous ("Morris" is a
    surname, "The" is not), so the known-word list decides instead of position.
    The failure this guards against — a model deleting a person, institution or
    product — is far more costly than an occasional false alarm.
    """
    from ai_engine.words import is_known_word

    found: set[str] = set()
    for span in sentence_spans(text):
        for token in re.findall(r"\b[A-Z][a-z]{2,}\b", span.text):
            if not is_known_word(token.lower()):
                found.add(token)
    return found


def verify_rewrite(original: str, candidate: str) -> tuple[bool, list[str]]:
    """Check a candidate sentence against the one it replaces.

    Returns ``(accepted, reasons)``. The reasons are written for a human reader,
    because they are surfaced in the API response when a rewrite is rejected.
    """
    reasons: list[str] = []
    candidate = candidate.strip()
    if not candidate:
        return False, ["the model returned an empty sentence"]
    if candidate == original.strip():
        return False, ["the model returned the sentence unchanged"]

    if len(sentence_spans(candidate)) > 1:
        reasons.append("it produced more than one sentence")
    if original.rstrip()[-1:] in ".?!" and candidate[-1:] != original.rstrip()[-1:]:
        reasons.append(
            f"it changed the terminal punctuation "
            f"({original.rstrip()[-1]!r} → {candidate[-1]!r})"
        )
    if not candidate[0].isupper():
        reasons.append("it did not start with a capital letter")

    missing_numbers = _numbers(original) - _numbers(candidate)
    if missing_numbers:
        reasons.append(f"it dropped the number(s) {sorted(missing_numbers)}")
    new_numbers = _numbers(candidate) - _numbers(original)
    if new_numbers:
        reasons.append(f"it invented the number(s) {sorted(new_numbers)}")

    missing_citations = _citations(original) - _citations(candidate)
    if missing_citations:
        reasons.append(f"it dropped the citation(s) {sorted(missing_citations)}")
    if _citations(candidate) - _citations(original):
        reasons.append("it added a citation the source did not have")

    missing_names = {name for name in _names(original) - _names(candidate)}
    if missing_names:
        reasons.append(f"it dropped the name(s) {sorted(missing_names)[:4]}")

    original_words = max(1, len(words(original)))
    ratio = len(words(candidate)) / original_words
    if ratio > MAX_GROWTH:
        reasons.append(f"it grew the sentence by {(ratio - 1) * 100:.0f}%")
    if ratio < MIN_SHRINK:
        reasons.append(f"it cut the sentence by {(1 - ratio) * 100:.0f}%")

    original_rules = {issue["rule"] for issue in grammar_report(original)["issues"]}
    new_rules = {issue["rule"] for issue in grammar_report(candidate)["issues"]} - original_rules
    if new_rules:
        reasons.append(
            "it introduced grammar defects the original did not have "
            f"({', '.join(sorted(new_rules))})"
        )

    return (not reasons), reasons


def _split_sentences(text: str) -> list[str]:
    spans = sentence_spans(text)
    if not spans:
        return [text.strip()] if text.strip() else []
    return [span.text for span in spans]


def _join(sentences: list[str]) -> str:
    return " ".join(part.strip() for part in sentences if part.strip())


def plan(text: str, threshold: float | None = None, max_sentences: int | None = None) -> dict:
    """Score each sentence and decide which ones the model should rewrite."""
    limit = settings.llm_max_sentences if max_sentences is None else max(1, max_sentences)
    cutoff = settings.llm_sentence_threshold if threshold is None else threshold
    detector = _scorer()
    rows = []
    for index, sentence in enumerate(_split_sentences(text)):
        word_count = len(words(sentence))
        score = round(float(detector.score(sentence)), 1)
        eligible = word_count >= MIN_WORDS and score >= cutoff
        reason = ""
        if word_count < MIN_WORDS:
            reason = f"only {word_count} words — too short to restructure safely"
        elif score < cutoff:
            reason = f"scores {score:.0f}, below the {cutoff:.0f} threshold"
        rows.append(
            {
                "index": index,
                "text": sentence,
                "words": word_count,
                "score": score,
                "selected": eligible,
                "reason": reason,
            }
        )
    selected = [row for row in rows if row["selected"]][:limit]
    chosen = {row["index"] for row in selected}
    for row in rows:
        if row["selected"] and row["index"] not in chosen:
            row["selected"] = False
            row["reason"] = f"beyond the per-request cap of {limit} sentences"
    return {
        "sentences": rows,
        "selected": sorted(chosen),
        "threshold": cutoff,
        "cap": limit,
        "total": len(rows),
    }


def _engine_fallback(sentence: str, mode: str) -> tuple[str, list[str]]:
    fallback = llm_prompts.engine_baseline(sentence, mode)
    if fallback.strip() and fallback.strip() != sentence.strip():
        return fallback.strip(), ["kept the deterministic rewrite instead"]
    return sentence, ["kept the original sentence — nothing passed the checks"]


def rewrite_sentence(
    sentence: str,
    *,
    mode: str = "human_written",
    context_before: str = "",
    context_after: str = "",
    backend: LLMBackend | None = None,
    seed: int | None = None,
    examples: list[llm_prompts.Example] | None = None,
) -> dict:
    """Rewrite one sentence, verify it, and fall back safely if it fails."""
    backend = backend or get_backend()
    if examples is None:
        examples = llm_prompts.retrieve_examples(
            f"{context_before} {sentence} {context_after}", mode
        )
    system, user = llm_prompts.build_sentence_prompt(
        sentence, mode, context_before=context_before, context_after=context_after,
        examples=examples,
    )
    try:
        result = backend.generate(system, user, temperature=0.7, max_tokens=300, seed=seed)
    except LLMUnavailable as exc:
        text, notes = _engine_fallback(sentence, mode)
        return {"text": text, "accepted": False, "reasons": [str(exc), *notes],
                "backend": backend.name, "model": "", "tokens": None}
    candidate, changed = llm_prompts.parse_sentence_response(result.text, sentence)
    if not changed:
        return {"text": sentence, "accepted": False,
                "reasons": ["the model judged the sentence already human"],
                "backend": result.backend, "model": result.model, "tokens": result.tokens}
    ok, reasons = verify_rewrite(sentence, candidate)
    if ok:
        return {"text": candidate, "accepted": True, "reasons": [],
                "backend": result.backend, "model": result.model, "tokens": result.tokens}
    text, notes = _engine_fallback(sentence, mode)
    return {"text": text, "accepted": False, "reasons": [*reasons, *notes],
            "backend": result.backend, "model": result.model, "tokens": result.tokens}


def deep_humanize(
    text: str,
    *,
    mode: str = "human_written",
    threshold: float | None = None,
    max_sentences: int | None = None,
    seed: int | None = None,
    backend_name: str | None = None,
    force_sentences: list[int] | None = None,
) -> dict:
    """Rewrite only the sentences that need it, then report what changed.

    ``force_sentences`` lets the caller (the editor's sentence toolbar) rewrite
    one specific sentence regardless of its score; the selection logic still
    runs, so the response shape never changes.
    """
    if not text.strip():
        raise ValueError("Nothing to rewrite.")
    backend = get_backend(backend_name)
    selection = plan(text, threshold, max_sentences)
    sentences = [row["text"] for row in selection["sentences"]]
    if force_sentences is not None:
        wanted = {index for index in force_sentences if 0 <= index < len(sentences)}
    else:
        wanted = set(selection["selected"])

    before_score = round(float(_scorer().score(text)), 2)
    outcomes = []
    rewritten = list(sentences)
    for index, sentence in enumerate(sentences):
        if index not in wanted:
            continue
        outcome = rewrite_sentence(
            sentence,
            mode=mode,
            context_before=sentences[index - 1] if index else "",
            context_after=sentences[index + 1] if index + 1 < len(sentences) else "",
            backend=backend,
            seed=seed,
            examples=llm_prompts.retrieve_examples(
                " ".join(sentences[max(0, index - 1): index + 2]), mode
            ),
        )
        rewritten[index] = outcome["text"]
        outcomes.append(
            {
                "index": index,
                "score": next(
                    row["score"] for row in selection["sentences"] if row["index"] == index
                ),
                "original": sentence,
                "text": outcome["text"],
                "accepted": outcome["accepted"],
                "reasons": outcome["reasons"],
            }
        )

    final_text = _join(rewritten)
    after_score = round(float(_scorer().score(final_text)), 2)
    accepted = sum(1 for item in outcomes if item["accepted"])
    return {
        "text": final_text,
        "mode": mode,
        "backend": backend.name,
        "selection": {
            "threshold": selection["threshold"],
            "cap": selection["cap"],
            "total_sentences": selection["total"],
            "selected": sorted(wanted),
            "skipped": [
                {"index": row["index"], "score": row["score"], "reason": row["reason"]}
                for row in selection["sentences"]
                if row["index"] not in wanted
            ],
            "sentences": selection["sentences"],
        },
        "rewrites": outcomes,
        "stats": {
            "requested": len(wanted),
            "accepted": accepted,
            "rejected": len(wanted) - accepted,
            "similarity_to_source": round(
                difflib.SequenceMatcher(None, text, final_text).ratio() * 100, 1
            ),
            "score_before": before_score,
            "score_after": after_score,
            "words_before": len(words(text)),
            "words_after": len(words(final_text)),
        },
        "caveats": [
            "Only the listed sentences were sent to the local model; everything "
            "else is untouched.",
            "Rewrites that failed the preservation checks were replaced by the "
            "deterministic engine's version or the original sentence.",
            "Scores are this project's own local estimate, not a third-party "
            "detector's verdict.",
        ],
    }


def resolve_mode(mode: str) -> str:
    """Map a tone preset or writing mode onto a prompt register.

    Tone presets and writing modes overlap but are not identical ("casual" is a
    preset, "informal" is the mode). Unknown values fall back to the default
    register rather than inventing prompt instructions.
    """
    key = (mode or "").strip().lower()
    aliases = {"casual": "informal", "concise": "shorten", "expanded": "expand",
               "natural": "human_written"}
    key = aliases.get(key, key)
    return key if key in llm_prompts.MODE_BRIEFS else "human_written"


def _llm_enabled() -> bool:
    """Indirection so tests can flip the switch on a frozen Settings object."""
    return settings.llm_enabled


def status() -> dict:
    """Report whether Deep Humanize is usable, without generating anything."""
    backend = get_backend()
    health = backend.health()
    available = bool(health.get("ok"))
    reasons: list[str] = []
    if not _llm_enabled():
        reasons.append(
            "Deep Humanize is switched off. Set HUMANISEAI_LLM_ENABLED=1 to enable it."
        )
    if not available:
        reasons.append(
            health.get("error")
            or f"{backend.name} is not responding at {health.get('url')}"
        )
    if health.get("backend") == "ollama" and health.get("ok") and not health.get(
        "model_present", True
    ):
        reasons.append(
            f"Model '{settings.ollama_model}' is not pulled yet: "
            f"run `ollama pull {settings.ollama_model}`."
        )
    return {
        "enabled": _llm_enabled(),
        "ready": _llm_enabled() and available,
        "backend": settings.llm_backend,
        "backends": ["ollama", "llamacpp"],
        "health": health,
        "mode": settings.ollama_model if backend.name == "ollama" else settings.llamacpp_model,
        "sentence_threshold": settings.llm_sentence_threshold,
        "sentence_cap": settings.llm_max_sentences,
        "timeout_seconds": settings.llm_timeout_seconds,
        "reasons": reasons,
    }
