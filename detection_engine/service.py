"""Independent AI detection and text-analysis service."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone
from typing import Any

from ai_engine.textutils import Span, sentence_spans
from detection_engine import compact_transformer
from detection_engine.attribution_model import AttributionModel, load_attribution_model
from detection_engine.benchmark import benchmark_summary
from detection_engine.built_in import load_built_in
from detection_engine.calibration import Calibration, load_calibration
from detection_engine.classifier import AI, HUMAN, MIXED, TrainedDetector, load_trained_detector
from detection_engine.features import extract_features
from detection_engine.heuristics import (
    attribution,
    category,
    challenge_points,
    explanation_bullets,
    probabilities,
    score_features,
    score_sentence,
    uncertainty,
)
from detection_engine.perplexity import compute_perplexity
from detection_engine.projections import project_detector_scores
from detection_engine.providers import run_external_checks
from detection_engine.reports import new_report_id
from detection_engine.transformer_detector import score_text as transformer_score
from detection_engine.word_model import WordModel, load_word_model

MODEL_NAME = "HAI-DX"
HEURISTIC_VERSION = "4.1-heuristic"
ENSEMBLE_VERSION = "4.2-transformer-ensemble"
# A fine-tuned transformer is far stronger than the heuristic on fluent text, so
# it leads the blend; the heuristic still tempers it on short or unusual inputs.
ENSEMBLE_TRANSFORMER_WEIGHT = 0.6


# A short first line without end punctuation, followed by a capital or a digit.
_HEADING_RE = re.compile(r"[^\n]{0,79}[^\n\s.!?,;:][ \t]*\n\s*(?=[A-Z0-9\"'“‘(])")
_HEADING_MAX_WORDS = 8
_BLANK_LINE_RE = re.compile(r"\n\s*\n")


def passage_spans(text: str) -> list[Span]:
    """Sentence spans with headings and separate paragraphs split off.

    The sentence splitter only breaks on end punctuation, so a heading would
    otherwise be scored, highlighted and rewritten as part of the sentence below
    it. Lines wrapped mid-sentence, as PDF text usually is, stay together.
    """
    spans: list[Span] = []

    def add(start: int, end: int) -> None:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            spans.append(Span(start, end, text[start:end]))

    for span in sentence_spans(text):
        start = span.start
        while start < span.end:
            gap = _BLANK_LINE_RE.search(text, start, span.end)
            stop = gap.start() if gap else span.end
            heading = _HEADING_RE.match(text, start, stop)
            if heading and len(heading.group().split()) <= _HEADING_MAX_WORDS:
                add(start, heading.end())
                start = heading.end()
                continue
            add(start, stop)
            start = gap.end() if gap else span.end
    return spans


def _top_drivers(signals, limit: int = 3) -> list[dict[str, object]]:
    """The strongest AI-leaning signals behind a passage, named for the UI."""
    ranked = sorted(
        (signal for signal in signals if signal.value >= 0.5),
        key=lambda signal: signal.contribution,
        reverse=True,
    )
    return [
        {"key": signal.key, "label": signal.label, "value": round(signal.value, 3)}
        for signal in ranked[:limit]
    ]


class DetectionService:
    """Analyse text for AI-like linguistic characteristics."""

    def __init__(
        self,
        trained: TrainedDetector | None | bool = None,
        calibration: Calibration | None | bool = None,
        attribution_model: AttributionModel | None | bool = None,
        use_transformer: bool | None = None,
    ) -> None:
        if trained is True or trained is None:
            trained = load_trained_detector()
        # Without a detector trained by the user, the built-in models score the
        # text. ``trained=False`` asks for the surface-style formula alone.
        built_in = load_built_in() if trained is None else None
        if built_in:
            trained = load_word_model()
        self.built_in = built_in if isinstance(trained, WordModel) else None
        self.trained = trained
        if calibration is True or calibration is None:
            calibration = load_calibration()
        self.calibration = calibration or None
        if attribution_model is True or attribution_model is None:
            attribution_model = load_attribution_model()
        self.attribution_model = attribution_model or None
        # The transformer signal is auto-attempted; it costs nothing when no
        # fine-tuned checkpoint is present, because the resolver returns early.
        self.use_transformer = True if use_transformer is None else bool(use_transformer)

    @property
    def model_version(self) -> str:
        if self.built_in:
            return self.built_in.version
        if self.trained:
            return str(self.trained.metadata.get("version", "0.1-trained"))
        return HEURISTIC_VERSION

    def _transformer(self, text: str) -> dict[str, Any]:
        if self.use_transformer:
            return transformer_score(text)
        return {
            "available": False,
            "model": None,
            "score": None,
            "note": "Transformer signal disabled for this request.",
        }

    def _combine(self, text: str, base: float, block: dict[str, Any]) -> tuple[float, float | None]:
        """The headline score, and its logit when the built-in models gave it."""
        value = block.get("score")
        if self.built_in and (value is None or block.get("bundled")):
            logit = self.built_in.logit(self.trained.logit(text), block.get("logit"))
            return round(self.built_in.probability(logit), 2), logit
        if value is None:
            return base, None
        blended = ENSEMBLE_TRANSFORMER_WEIGHT * float(value) + (1.0 - ENSEMBLE_TRANSFORMER_WEIGHT) * base
        return round(max(0.0, min(100.0, blended)), 2), None

    def _base_score(self, text: str) -> float:
        if self.trained:
            return round(float(self.trained.score(text)), 2)
        return round(score_features(extract_features(text))[0], 2)

    def score(self, text: str) -> float:
        """The same number ``analyse`` reports, without the explanation."""
        return self._combine(text, self._base_score(text), self._transformer(text))[0]

    def log_odds(self, text: str) -> float:
        """The score as an open-ended number, for comparing two wordings of a passage.

        Percentages flatten out near 100, where a real improvement would round to
        nothing. Unlike ``score`` this also reads short passages with the transformer,
        so that a wording that is one word shorter is not judged by another model.
        """
        if self.built_in and self.use_transformer and compact_transformer.available():
            return self.built_in.logit(self.trained.logit(text), compact_transformer.document_logit(text))
        if self.built_in:
            return self.built_in.logit(self.trained.logit(text), None)
        share = min(0.9999, max(0.0001, self._base_score(text) / 100.0))
        return math.log(share / (1.0 - share))

    def calibration_status(self, built_in_used: bool = True) -> dict[str, Any]:
        if self.calibration:
            return {"active": True, "metrics": self.calibration.metrics}
        if self.built_in and built_in_used:
            return {"active": True, "metrics": self.built_in.calibration}
        return {"active": False, "metrics": None}

    def _probabilities(self, score: float, text: str | None = None) -> dict[str, float]:
        """Three-way probabilities, preferring the trained model's own output.

        A three-class trained classifier reports human/mixed/ai directly, which
        is more faithful than deriving a split from one score; otherwise fall
        back to the fitted calibration band, then to the default mapping.
        """
        getter = getattr(self.trained, "class_probabilities", None)
        if getter is not None and text is not None:
            raw = getter(text)
            if {HUMAN, MIXED, AI} <= set(raw):
                return {
                    "ai_generated": round(raw[AI] * 100.0, 1),
                    "ai_assisted_or_paraphrased": round(raw[MIXED] * 100.0, 1),
                    "likely_human": round(raw[HUMAN] * 100.0, 1),
                }
        if self.calibration:
            return self.calibration.probabilities(score)
        if self.built_in:
            return {
                "ai_generated": round(score, 1),
                "ai_assisted_or_paraphrased": 0.0,
                "likely_human": round(100.0 - score, 1),
            }
        return probabilities(score)

    def _attribution(self, text: str, features, score: float) -> dict[str, object]:
        """Prefer a trained attribution classifier; fall back to weak cues."""
        if self.attribution_model is not None:
            return self._trained_attribution(text)
        block = attribution(text, features, score)
        block["source"] = "heuristic_cues"
        return block

    def _trained_attribution(self, text: str) -> dict[str, object]:
        ranked = self.attribution_model.predict(text)  # type: ignore[union-attr]
        top = ranked[0] if ranked else {"model": "indeterminate", "probability": 0.0}
        runner = ranked[1] if len(ranked) > 1 else None
        probability = float(top["probability"])
        confidence = "moderate" if probability >= 0.5 else "low"
        summary = (
            f"Most consistent with {top['model']} "
            f"({round(probability * 100)}% confidence"
            + (f"; next {runner['model']} {round(float(runner['probability']) * 100)}%)" if runner else ")")
        )
        return {
            "confidence": confidence,
            "family": top["model"],
            "cue_count": len(ranked),
            "cues": [f"{item['model']} {round(float(item['probability']) * 100)}%" for item in ranked[:3]],
            "summary": summary,
            "note": (
                "Statistical estimate from a locally trained classifier. Instruction-tuned "
                "models converge stylistically, so treat low-confidence results as indeterminate."
            ),
            "probabilities": ranked,
            "source": "trained_classifier",
        }

    def analyse(
        self,
        text: str,
        include_sentences: bool = True,
        include_paragraphs: bool = True,
        report_id: str | None = None,
        include_external: bool = False,
    ) -> dict[str, Any]:
        features = extract_features(text)
        heuristic_score, signals = score_features(features)
        # Extracting features twice for the document and its single paragraph is
        # pure waste; reuse the document result when there is one block.
        blocks = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
        single_block = len(blocks) == 1
        if self.trained:
            score = round(float(self.trained.score(text)), 2)
            block_scores: list[float] = []
        else:
            score = round(heuristic_score, 2)
            block_scores = [round(heuristic_score, 2)] if single_block else []

        # base_score is the score before the transformer, so both can be shown.
        base_score = score
        transformer_block = self._transformer(text)
        ensemble = transformer_block.get("score") is not None
        score, logit = self._combine(text, score, transformer_block)
        if self.trained and single_block:
            block_scores = [score]

        sentences = [span.text for span in passage_spans(text)]
        sentence_results = []
        if include_sentences:
            for index, sentence in enumerate(sentences):
                result = score_sentence(sentence)
                sentence_results.append(
                    {
                        "index": index,
                        "text": sentence,
                        "score": result["score"],
                        "label": result["label"],
                        "signals": result.get("signals", []),
                    }
                )
        paragraph_results = []
        if include_paragraphs:
            for index, block in enumerate(blocks):
                word_count = len(block.split())
                if single_block:
                    block_signals = signals
                elif word_count >= 20:
                    block_signals = score_features(extract_features(block))[1]
                else:
                    block_signals = []
                if index < len(block_scores):
                    block_score = block_scores[index]
                elif self.trained:
                    block_score = self.score(block) if word_count >= 20 else heuristic_score
                else:
                    block_score = (
                        sum(signal.contribution for signal in block_signals)
                        * 100.0
                        / (sum(signal.weight for signal in block_signals) or 1.0)
                        if word_count >= 20
                        else heuristic_score
                    )
                paragraph_results.append(
                    {
                        "index": index,
                        "text": block,
                        "score": round(block_score, 2),
                        "label": category(block_score),
                        "word_count": word_count,
                        "drivers": _top_drivers(block_signals),
                    }
                )

        # Each flag names its signal and quotes the sentence, as the report promises.
        flags = [
            {
                "index": item["index"],
                "quote": item["text"],
                "label": item["label"],
                "score": item["score"],
                "signals": [driver["label"] for driver in item.get("signals", [])],
            }
            for item in sentence_results
            if item["label"] in {"ai", "mixed"}
        ]

        if logit is not None:
            uncertainty_block = self.built_in.uncertainty(logit, features.word_count)
        else:
            uncertainty_block = uncertainty(features, signals, score)
        weight = ENSEMBLE_TRANSFORMER_WEIGHT if ensemble else 0.0
        if ensemble and logit is not None:
            weight = self.built_in.payload["transformer_share"]
        report = {
            "report_id": report_id or new_report_id(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": {
                "name": MODEL_NAME,
                "version": ENSEMBLE_VERSION if ensemble and logit is None else self.model_version,
                "base_version": self.model_version,
            },
            "score": score,
            "transformer": {
                **transformer_block,
                "ensemble": ensemble,
                "weight": weight,
                "base_score": base_score,
            },
            "category": category(score) if logit is None else self.built_in.category(score),
            "probabilities": self._probabilities(score, text),
            "calibration": self.calibration_status(built_in_used=logit is not None),
            "benchmark": benchmark_summary() or (self.built_in.benchmark if logit is not None else None),
            "uncertainty": uncertainty_block,
            "attribution": self._attribution(text, features, score),
            "features": features.to_dict(),
            "signals": [
                {
                    "key": signal.key,
                    "label": signal.label,
                    "value": round(signal.value, 3),
                    "weight": signal.weight,
                    "detail": signal.detail,
                }
                for signal in signals
            ],
            "challenge": challenge_points(features, signals),
            "detector_projection": project_detector_scores(
                signals, score, margin=float(uncertainty_block.get("margin", 20.0))
            ),
            "analysis": explanation_bullets(features, signals, sentences),
            "flags": flags,
            "sentences": sentence_results,
            "paragraphs": paragraph_results,
            "metadata": {
                "char_count": features.char_count,
                "word_count": features.word_count,
                "sentence_count": features.sentence_count,
                "paragraph_count": features.paragraph_count,
                "language": "English",
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            },
            "disclaimer": (
                "These results indicate the probability of AI-generated content. "
                "They are not a definitive verdict."
            ),
        }
        if include_external:
            report["external_checks"] = run_external_checks(text)
            # A second *measured* signal, independent of the heuristic: how
            # predictable the text is under a reference language model.
            report["perplexity"] = compute_perplexity(text)
        return report