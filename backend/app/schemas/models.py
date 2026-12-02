"""Pydantic request models for the v1 API."""

from __future__ import annotations

from enum import Enum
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
    include_readiness: bool = True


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

class CoachRequest(BaseModel):
    """Rewrite-and-verify request: iteratively audit and improve the output."""

    text: str = Field(..., min_length=1, max_length=200_000)
    mode: WritingMode = WritingMode.HUMAN_WRITTEN
    rewrite_level: RewriteLevel = RewriteLevel.BALANCED
    language: LanguageConvention = LanguageConvention.BRITISH_ENGLISH
    max_attempts: int = Field(default=3, ge=1, le=4)
    min_severity: str = Field(default="medium", pattern="^(high|medium|low)$")
    seed: int = 42

    def to_write_request(self, text: str, mode: str) -> WriteRequest:
        return WriteRequest(
            text=text,
            mode=WritingMode(mode),
            rewrite_level=self.rewrite_level,
            language=self.language,
            seed=self.seed,
        )


class PlagiarismSource(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1, max_length=400_000)


class PlagiarismRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=400_000)
    sources: list[PlagiarismSource] = Field(default_factory=list, max_length=50)
    folder: str | None = Field(default=None, max_length=1_000)


class ContinueRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=400_000)
    context: str = Field(default="", max_length=400_000)


class TonePreset(str, Enum):
    ACADEMIC = "academic"
    FORMAL = "formal"
    SIMPLE = "simple"
    CASUAL = "casual"
    NATURAL = "natural"
    CONCISE = "concise"
    EXPANDED = "expanded"


class RetoneRequest(BaseModel):
    """Rewrite a passage into a named voice."""

    text: str = Field(..., min_length=1, max_length=200_000)
    preset: TonePreset = TonePreset.NATURAL
    rewrite_level: RewriteLevel = RewriteLevel.BALANCED
    max_attempts: int = Field(default=2, ge=1, le=4)


class DeepRequest(BaseModel):
    """Deep Humanize: sentence-level rewriting with a local generative model."""

    text: str = Field(..., min_length=1, max_length=200_000)
    mode: WritingMode = WritingMode.HUMAN_WRITTEN
    preset: TonePreset | None = None
    threshold: float | None = Field(default=None, ge=0, le=100)
    max_sentences: int | None = Field(default=None, ge=1, le=200)
    seed: int | None = None
    backend: str | None = None
    sentences: list[int] | None = Field(
        default=None,
        max_length=200,
        description="Rewrite these sentence indices regardless of score.",
    )


class DeepPlanRequest(BaseModel):
    """Dry run: which sentences would Deep Humanize send to the model?"""

    text: str = Field(..., min_length=1, max_length=200_000)
    threshold: float | None = Field(default=None, ge=0, le=100)
    max_sentences: int | None = Field(default=None, ge=1, le=200)


class SynonymRequest(BaseModel):
    """Word or document to propose same-class alternatives for."""

    text: str = Field(default="", max_length=400_000)
    word: str = Field(default="", max_length=80)
    limit: int = Field(default=6, ge=1, le=12)


class QuotesRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=400_000)
