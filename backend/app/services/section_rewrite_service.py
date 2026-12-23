"""Rewrite selected sentences until the local detector reads them as human.

Each sentence is handled on its own. Candidates are produced in order, gentlest
first and always in the requested style, and the first one the detector labels
human is kept, so the text changes no more than it has to. Candidates that lose
a number or citation, or change the length too much, are never used. When no
candidate passes, the best improvement is kept and reported as still flagged.
The chosen sentences are then improved once more with measured edits, judged in
their surroundings, so that the score of the whole text falls too.

The score is this project's own detector. It says nothing certain about who
wrote the text, or about what any other detector will report.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import replace

from ai_engine import resources
from ai_engine.config import LanguageConvention, RewriteLevel, WritingConfig, WritingMode
from ai_engine.quality import quality_check
from ai_engine.refiner import Refiner, detector_measure
from ai_engine.similarity import semantic_similarity, similarity_available
from ai_engine.textutils import Span
from backend.app.core.config import settings
from backend.app.schemas.models import RewriteSectionsRequest
from backend.app.services import prompt_service
from backend.app.services.model_service import (
    get_detector,
    get_engine,
    get_ollama_adapter,
    get_writer_chain,
)
from detection_engine.heuristics import score_sentence
from detection_engine.service import passage_spans

logger = logging.getLogger(__name__)

LLM_ATTEMPTS = 3
MEASURED_SECONDS = 25.0
READS_AS_AI = 45.0  # the whole text; below this the detector reports it as human
MIN_SIMILARITY = 65.0
LENGTH_RATIO = (0.45, 2.2)

# Styles to try after the requested one. Each stays in a compatible register:
# academic and formal text must not pick up casual wording to lower a score.
_FALLBACK_MODES: dict[WritingMode, tuple[WritingMode, ...]] = {
    WritingMode.ACADEMIC: (WritingMode.FLOWING,),
    WritingMode.FORMAL: (WritingMode.FLOWING,),
    WritingMode.HUMAN_WRITTEN: (WritingMode.FLOWING, WritingMode.PARAPHRASE),
    WritingMode.SIMPLE: (WritingMode.HUMAN_WRITTEN,),
    WritingMode.INFORMAL: (WritingMode.SIMPLE,),
}
_LIST_MARKER_RE = re.compile(r"^(?:[-*•>#|]+|\d+[.)])\s+")


def _document_spelling(text: str, default: LanguageConvention) -> LanguageConvention:
    """The spelling the document already uses, so rewritten sentences match it."""
    us_to_gb = resources.us_to_gb_spelling()
    words = re.findall(r"[a-z]+", text.lower())
    british_forms = set(us_to_gb.values())
    american = sum(word in us_to_gb for word in words)
    british = sum(word in british_forms for word in words)
    if american == british:
        return default
    if american > british:
        return LanguageConvention.AMERICAN_ENGLISH
    return LanguageConvention.BRITISH_ENGLISH


class _Writer:
    """The selected language model, dropped for the rest of the request if it fails."""

    def __init__(self, request: RewriteSectionsRequest) -> None:
        use_local = request.use_local_llm
        asked_for_llm = use_local or request.use_cloud_llm or request.use_crew
        # Same default as /write: use Ollama when it is running, never the cloud.
        if (
            not asked_for_llm
            and settings.prefer_local_llm_writer
            and get_ollama_adapter().available()
        ):
            use_local = True
        self.warnings: list[str] = []
        self.used: set[str] = set()
        self.chain = get_writer_chain(
            use_local_llm=use_local,
            use_cloud_llm=request.use_cloud_llm,
            provider=request.llm_provider,
            model=request.llm_model,
            use_crew=request.use_crew,
        )
        if asked_for_llm and not self.chain:
            self.warnings.append(
                "The selected AI model is unavailable, so the built-in rules were used."
            )

    def write(self, text: str, config: WritingConfig) -> str | None:
        while self.chain:
            writer = self.chain[0]
            name = str(getattr(writer, "name", "AI model"))
            try:
                output = writer.process(text, config).text
            except Exception as exc:  # noqa: BLE001 - fall through to the next writer
                logger.warning("Writer %s failed during section rewrite: %s", name, exc)
                self.warnings.append(f"{name} stopped responding, so another writer was used.")
                self.chain.pop(0)
                continue
            self.used.add(name)
            if getattr(writer, "third_party_llm", False):
                note = "The selected sentences were sent to a third-party AI provider."
                if note not in self.warnings:
                    self.warnings.append(note)
            return output
        return None


def _candidates(text: str, config: WritingConfig, writer: _Writer) -> Iterator[str]:
    for attempt in range(LLM_ATTEMPTS):
        output = writer.write(text, replace(config, seed=config.seed + attempt))
        if output is None:
            break
        yield output
    engine = get_engine()
    modes = (config.mode, *_FALLBACK_MODES.get(config.mode, (WritingMode.FLOWING,)))
    for mode in modes:
        for level in (RewriteLevel.BALANCED, RewriteLevel.MAX):
            for seed in range(3):
                attempt_config = replace(
                    config,
                    mode=mode,
                    rewrite_level=level,
                    seed=config.seed + seed,
                    extra={**config.extra, "curated_only": True},
                )
                yield engine.process(text, attempt_config).text


def _is_safe(original: str, candidate: str) -> bool:
    ratio = len(candidate.split()) / max(1, len(original.split()))
    if not LENGTH_RATIO[0] <= ratio <= LENGTH_RATIO[1]:
        return False
    if quality_check(original, candidate)["summary"]["status"] == "fail":
        return False
    if similarity_available():
        similarity = semantic_similarity(original, candidate).get("score")
        if similarity is not None and similarity < MIN_SIMILARITY:
            return False
    return True


def _rewrite_sentence(original: str, config: WritingConfig, writer: _Writer) -> dict:
    marker_match = _LIST_MARKER_RE.match(original)
    marker = marker_match.group() if marker_match else ""
    # Lines wrapped inside a sentence would hide phrases that span the break.
    source = re.sub(r"\s*\n\s*", " ", original[len(marker) :])
    before = score_sentence(original)
    best, best_score = original, float(before["score"])
    label = str(before["label"])
    tried: set[str] = {source}
    if label != "human":
        for output in _candidates(source, config, writer):
            candidate = re.sub(r"\s*\n\s*", " ", output).strip()
            candidate = candidate[:1].upper() + candidate[1:] if source[:1].isupper() else candidate
            if not candidate or candidate in tried:
                continue
            tried.add(candidate)
            result = score_sentence(marker + candidate)
            if float(result["score"]) >= best_score or not _is_safe(source, candidate):
                continue
            best, best_score, label = marker + candidate, float(result["score"]), result["label"]
            if label == "human":
                break
    return {
        "original": original,
        "rewritten": best,
        "score_before": before["score"],
        "score_after": best_score,
        "reads_human": label == "human",
        "changed": best != original,
        "attempts": len(tried) - 1,
    }


def _improve_in_place(text: str, spans: list[Span], results: list[dict], config: WritingConfig) -> str:
    """Lower the score of the whole text by editing only the chosen sentences."""
    detector = get_detector()
    # A sentence can look fine by itself in a text that reads as AI. The user picked
    # it, so work on it too, unless there is nothing left to bring down.
    everything = detector.score(text) >= READS_AS_AI
    flagged = {item["index"]: item for item in results if everything or item["changed"] or not item["reads_human"]}
    if not flagged:
        return text
    refiner = Refiner(get_engine(), detector_measure(detector))
    refined = refiner.refine(text, config, only=set(flagged), budget=MEASURED_SECONDS / 2, spans=spans)
    pieces, cursor = [], 0
    for index, (span, sentence) in enumerate(zip(spans, refined.sentences, strict=True)):
        item = flagged.get(index)
        if item and sentence != span.text:
            after = score_sentence(sentence)
            human = after["label"] == "human"
            if (item["reads_human"] and not human) or not _is_safe(item["original"], sentence):
                sentence = span.text
            else:
                item.update(rewritten=sentence, score_after=float(after["score"]), reads_human=human, changed=True)
        pieces += [text[cursor : span.start], sentence]
        cursor = span.end
    return "".join(pieces) + text[cursor:]


def _with_drafts(text: str, spans: list[Span], results: list[dict]) -> tuple[str, list[Span]]:
    rewritten = {item["index"]: item["rewritten"] for item in results}
    output, moved, cursor = "", [], 0
    for index, span in enumerate(spans):
        output += text[cursor : span.start]
        start, cursor = len(output), span.end
        output += rewritten.get(index, span.text)
        moved.append(Span(start, len(output), output[start:]))
    return output + text[cursor:], moved


def _best_in_place(text: str, spans: list[Span], results: list[dict], config: WritingConfig, keep_drafts: bool) -> tuple[str, list[dict]]:
    """Improve the drafts, and the user's own sentences as well, and keep the better text.

    A language model's drafts are kept as the starting point: the user chose that writer.
    """
    versions = []
    for own_words in (False,) if keep_drafts else (False, True):
        items = [dict(item) for item in results]
        if own_words:
            for item in items:
                before = score_sentence(item["original"])
                item.update(rewritten=item["original"], score_after=item["score_before"], changed=False, reads_human=before["label"] == "human")
        draft, moved = _with_drafts(text, spans, items)
        improved = _improve_in_place(draft, moved, items, config)
        flagged = sum(not item["reads_human"] for item in items)
        versions.append((flagged, get_detector().score(improved), len(versions), improved, items))
    _, _, _, best, items = min(versions)
    return best, items


def rewrite_sections(request: RewriteSectionsRequest) -> dict:
    spans = passage_spans(request.text)
    chosen = sorted(set(request.sentences))
    if chosen[0] < 0 or chosen[-1] >= len(spans):
        raise ValueError("The text changed since it was checked. Run detection again.")
    config = request.to_config()
    config.language = _document_spelling(request.text, config.language)
    instruction, version = prompt_service.instruction_for(config.mode.value)
    if instruction:
        config.extra.update(prompt_instruction=instruction, prompt_version=version)
    writer = _Writer(request)

    results = [{"index": index, **_rewrite_sentence(spans[index].text, config, writer)} for index in chosen]
    text, results = _best_in_place(request.text, spans, results, config, keep_drafts=bool(writer.used))

    still_flagged = sum(not item["reads_human"] for item in results)
    return {
        "text": text,
        "mode": config.mode.value,
        "sentences": results,
        "reads_human": len(results) - still_flagged,
        "still_flagged": still_flagged,
        "writers": sorted(writer.used),
        "warnings": writer.warnings,
    }
