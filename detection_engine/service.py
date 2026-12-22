"""Independent AI detection and text-analysis service."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

from ai_engine.textutils import Span, sentence_spans
from detection_engine.attribution_model import AttributionModel, load_attribution_model
from detection_engine.benchmark import benchmark_summary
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
        if self.trained:
            return str(self.trained.metadata.get("version", "0.1-trained"))
        return HEURISTIC_VERSION

    def score(self, text: str) -> float:
        if self.trained:
            return round(self.trained.score(text), 2)
        features = extract_features(text)
        return round(score_features(features)[0], 2)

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

        # Ensemble with the fine-tuned transformer when one is on file. The
        # heuristic score is kept as base_score so the report can show both.
        base_score = score
        transformer_block = (
            transformer_score(text)
            if self.use_transformer
            else {
                "available": False,
                "model": None,
                "score": None,
                "note": "Transformer signal disabled for this request.",
            }
        )
        transformer_value = transformer_block.get("score")
        ensemble = transformer_value is not None
        if ensemble:
            blended = (
                ENSEMBLE_TRANSFORMER_WEIGHT * float(transformer_value)
                + (1.0 - ENSEMBLE_TRANSFORMER_WEIGHT) * score
            )
            score = round(max(0.0, min(100.0, blended)), 2)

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

        uncertainty_block = uncertainty(features, signals, score)
        report = {
            "report_id": report_id or new_report_id(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": {
                "name": MODEL_NAME,
                "version": ENSEMBLE_VERSION if ensemble else self.model_version,
                "base_version": self.model_version,
            },
            "score": score,
            "transformer": {
                **transformer_block,
                "ensemble": ensemble,
                "weight": ENSEMBLE_TRANSFORMER_WEIGHT if ensemble else 0.0,
                "base_score": base_score,
            },
            "category": category(score),
            "probabilities": self._probabilities(score, text),
            "calibration": {
                "active": bool(self.calibration),
                "metrics": self.calibration.metrics if self.calibration else None,
            },
            "benchmark": benchmark_summary(),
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