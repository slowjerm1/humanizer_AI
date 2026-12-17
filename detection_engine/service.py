"""Independent AI detection and text-analysis service."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

from ai_engine.textutils import sentence_spans
from detection_engine.attribution_model import AttributionModel, load_attribution_model
from detection_engine.calibration import Calibration, load_calibration
from detection_engine.classifier import TrainedDetector, load_trained_detector
from detection_engine.features import extract_features
from detection_engine.heuristics import (
    attribution,
    category,
    explanation_bullets,
    probabilities,
    score_features,
    score_sentence,
    uncertainty,
)
from detection_engine.perplexity import compute_perplexity
from detection_engine.providers import run_external_checks
from detection_engine.reports import new_report_id

MODEL_NAME = "HAI-DX"
HEURISTIC_VERSION = "4.1-heuristic"


class DetectionService:
    """Analyse text for AI-like linguistic characteristics."""

    def __init__(
        self,
        trained: TrainedDetector | None | bool = None,
        calibration: Calibration | None | bool = None,
        attribution_model: AttributionModel | None | bool = None,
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

    def _probabilities(self, score: float) -> dict[str, float]:
        """Use the fitted band when calibration is present, else the defaults."""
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
        sentences = [span.text for span in sentence_spans(text)]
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
                    }
                )
        paragraph_results = []
        if include_paragraphs:
            for index, block in enumerate(blocks):
                if index < len(block_scores):
                    block_score = block_scores[index]
                elif self.trained:
                    block_score = self.score(block) if len(block.split()) >= 20 else heuristic_score
                else:
                    block_score = round(score_features(extract_features(block))[0], 2) \
                        if len(block.split()) >= 20 else heuristic_score
                paragraph_results.append(
                    {
                        "index": index,
                        "text": block,
                        "score": block_score,
                        "label": category(block_score),
                        "word_count": len(block.split()),
                    }
                )
        report = {
            "report_id": report_id or new_report_id(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": {"name": MODEL_NAME, "version": self.model_version},
            "score": score,
            "category": category(score),
            "probabilities": self._probabilities(score),
            "calibration": {
                "active": bool(self.calibration),
                "metrics": self.calibration.metrics if self.calibration else None,
            },
            "uncertainty": uncertainty(features, signals, score),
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
            "analysis": explanation_bullets(features, signals, sentences),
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