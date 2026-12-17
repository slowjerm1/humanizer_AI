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
    # Optional local LLM (Ollama). Default remains the deterministic engine.
    use_local_llm: bool = False
    llm_model: str | None = Field(default=None, max_length=120)
    # Optional third-party cloud LLM provider (Groq/OpenRouter/Gemini).
    use_cloud_llm: bool = False
    llm_provider: str | None = Field(default=None, max_length=40)
    # Optional CrewAI multi-agent backend (runs on the local Ollama server).
    use_crew: bool = False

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
            use_local_llm=self.use_local_llm,
            llm_model=self.llm_model,
            llm_provider=self.llm_provider,
        )


class DetectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1_000_000)
    include_sentences: bool = True
    include_paragraphs: bool = True
    include_readiness: bool = True
    include_external: bool = False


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


class AttributionTrainRequest(BaseModel):
    """Train the multi-class generator-attribution model from a labelled CSV."""

    csv_path: str
    text_column: str = "text"
    label_column: str = "label"


class CalibrationRequest(BaseModel):
    """Fit the score->probability calibration from a labelled CSV."""

    csv_path: str
    text_column: str = "text"
    label_column: str = "label"


class DetectorTestRequest(BaseModel):
    """Run the configured external detectors on a sample of text."""

    text: str = Field(..., min_length=1, max_length=200_000)
    providers: list[str] | None = None


class DetectionFeedbackRequest(BaseModel):
    """A user-verified label used to retrain the local detector."""

    text: str = Field(..., min_length=1, max_length=200_000)
    label: str = Field(..., pattern="^(ai|human|mixed)$")
    note: str = Field(default="", max_length=500)


class CoachRequest(BaseModel):
    """Rewrite-and-verify request: iteratively audit and improve the output."""

    text: str = Field(..., min_length=1, max_length=200_000)
    mode: WritingMode = WritingMode.HUMAN_WRITTEN
    rewrite_level: RewriteLevel = RewriteLevel.BALANCED
    language: LanguageConvention = LanguageConvention.BRITISH_ENGLISH
    max_attempts: int = Field(default=3, ge=1, le=4)
    min_severity: str = Field(default="medium", pattern="^(high|medium|low)$")
    seed: int = 42
    use_local_llm: bool = False
    llm_model: str | None = Field(default=None, max_length=120)
    use_cloud_llm: bool = False
    llm_provider: str | None = Field(default=None, max_length=40)

    def to_write_request(self, text: str, mode: str) -> WriteRequest:
        return WriteRequest(
            text=text,
            mode=WritingMode(mode),
            rewrite_level=self.rewrite_level,
            language=self.language,
            seed=self.seed,
            use_local_llm=self.use_local_llm,
            llm_model=self.llm_model,
            use_cloud_llm=self.use_cloud_llm,
            llm_provider=self.llm_provider,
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


class QuotesRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=400_000)


class CloudProviderTestRequest(BaseModel):
    provider: str = Field(..., max_length=40)
    model: str | None = Field(default=None, max_length=120)
