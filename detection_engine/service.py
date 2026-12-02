"""Independent AI detection and text-analysis service."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

from ai_engine.textutils import sentence_spans
from detection_engine.classifier import TrainedDetector, load_trained_detector
from detection_engine.features import extract_features
from detection_engine.heuristics import (
    category,
    explanation_bullets,
    probabilities,
    score_features,
    score_sentence,
    uncertainty,
)
from detection_engine.reports import new_report_id

MODEL_NAME = "HAI-DX"
HEURISTIC_VERSION = "4.1-heuristic"


class DetectionService:
    """Analyse text for AI-like linguistic characteristics."""

    def __init__(self, trained: TrainedDetector | None | bool = None) -> None:
        if trained is True or trained is None:
            trained = load_trained_detector()
        self.trained = trained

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

    def analyse(
        self,
        text: str,
        include_sentences: bool = True,
        include_paragraphs: bool = True,
        report_id: str | None = None,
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
            "probabilities": probabilities(score),
            "uncertainty": uncertainty(features, signals, score),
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
        return report