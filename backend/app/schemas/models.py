"""Pydantic request models for the v1 API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ai_engine.config import (
    LanguageConvention,
    RewriteLevel,
    Tone,
    WritingConfig,
    WritingLevel,
    WritingMode,
)


class WriteRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=400_000)
    mode: WritingMode = WritingMode.HUMAN_WRITTEN
    custom_style: bool = False
    custom_instructions: str = Field(default="", max_length=2_000)
    rewrite_level: RewriteLevel = RewriteLevel.BALANCED
    writing_level: WritingLevel = WritingLevel.DEFAULT
    tone: Tone = Tone.FREE
    language: LanguageConvention = LanguageConvention.BRITISH_ENGLISH
    preserve_meaning: bool = True
    preserve_citations: bool = True
    preserve_structure: bool = True
    preserve_technical_terms: bool = True
    seed: int = 42

    def to_config(self) -> WritingConfig:
        return WritingConfig(
            mode=self.mode,
            custom_style=self.custom_style,
            custom_instructions=self.custom_instructions,
            rewrite_level=self.rewrite_level,
            writing_level=self.writing_level,
            tone=self.tone,
            language=self.language,
            preserve_meaning=self.preserve_meaning,
            preserve_citations=self.preserve_citations,
            preserve_structure=self.preserve_structure,
            preserve_technical_terms=self.preserve_technical_terms,
            seed=self.seed,
        )


class DetectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1_000_000)
    include_sentences: bool = True
    include_paragraphs: bool = True


class CompareRequest(BaseModel):
    original: str = Field(..., min_length=1, max_length=400_000)
    revised: str = Field(..., min_length=1, max_length=400_000)


class QualityRequest(BaseModel):
    original: str = Field(..., min_length=1, max_length=400_000)
    revised: str = Field(..., min_length=1, max_length=400_000)


class CustomStyleRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    config: dict[str, Any]


class RobustnessRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=200_000)
    attack: str | None = None
    seed: int = 42


class EvaluateWritingRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=200_000)
    modes: list[WritingMode] | None = None


class TrainDetectorRequest(BaseModel):
    csv_path: str
    text_column: str = "text"
    label_column: str = "label"