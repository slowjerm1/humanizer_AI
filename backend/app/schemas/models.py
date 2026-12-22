"""Pydantic request models for the v1 API."""

from __future__ import annotations

from typing import Any, Literal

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
    # Words that must come through unchanged.
    frozen_terms: list[str] = Field(default_factory=list, max_length=200)
    # Share of everyday phrases to reword (0 = only stock phrasing is edited).
    paraphrase_rate: float = Field(default=0.0, ge=0.0, le=1.0)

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
            extra={
                **({"frozen_terms": self.frozen_terms} if self.frozen_terms else {}),
                **({"paraphrase_rate": self.paraphrase_rate} if self.paraphrase_rate else {}),
            },
        )


class InteractiveParaphraseRequest(WriteRequest):
    """The Paraphraser screen: a named mode and a 1-4 strength."""

    paraphrase_mode: str = Field(default="Standard", max_length=40)
    strength: int = Field(default=2, ge=1, le=4)


class UndetectableRequest(BaseModel):
    """Rewrite text until the local detector scores it as human, within a budget.

    Each attempt rewrites with the deterministic engine and is re-scored by the
    detection engine; the rewrite profile escalates (higher intensity, simpler
    register, shorter sentences, new seed) until the target AI probability is
    reached, the text stops changing, or the attempt budget runs out. Candidates
    that fail the quality or meaning-preservation gate are never adopted, so the
    result stays accurate even when the score cannot be driven lower.
    """

    text: str = Field(..., min_length=1, max_length=400_000)
    target_ai_probability: float = Field(default=25.0, ge=0.0, le=100.0)
    max_attempts: int = Field(default=6, ge=1, le=10)
    mode: WritingMode = WritingMode.HUMAN_WRITTEN
    language: LanguageConvention = LanguageConvention.BRITISH_ENGLISH
    preserve_meaning: bool = True
    preserve_citations: bool = True
    preserve_structure: bool = True
    preserve_technical_terms: bool = True
    seed: int = 42
    rewrite_level: RewriteLevel = RewriteLevel.BALANCED

    def to_config(self) -> WritingConfig:
        return WritingConfig(
            mode=self.mode,
            language=self.language,
            preserve_meaning=self.preserve_meaning,
            preserve_citations=self.preserve_citations,
            preserve_structure=self.preserve_structure,
            preserve_technical_terms=self.preserve_technical_terms,
            seed=self.seed,
            rewrite_level=self.rewrite_level,
        )


class RewriteSectionsRequest(WriteRequest):
    """Rewrite chosen sentences until the local detector reads each one as human.

    ``sentences`` holds indices from the ``sentences`` list that ``/detect``
    returns for the same text. Everything else in the text is left untouched.
    """

    sentences: list[int] = Field(..., min_length=1, max_length=2_000)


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


class AcceptedPairRequest(BaseModel):
    """An accepted (AI draft -> human rewrite) pair used to improve the humanizer.

    Recording a pair feeds the learned lexicon merged into later best-of-N
    rewrites and builds the on-disk corpus that LoRA fine-tuning consumes.
    """

    ai_text: str = Field(..., min_length=1, max_length=400_000)
    human_text: str = Field(..., min_length=1, max_length=400_000)
    mode: WritingMode = WritingMode.HUMAN_WRITTEN
    ai_probability_before: float | None = Field(default=None, ge=0.0, le=100.0)
    ai_probability_after: float | None = Field(default=None, ge=0.0, le=100.0)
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


class ProofreadRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=400_000)
    dialect: Literal["any", "en-GB", "en-US"] = "any"
    ignore: list[str] = Field(default_factory=list, max_length=2_000)
    style: bool = True


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=400_000)
    length: Literal["short", "medium", "detailed"] = "medium"
    focus: str = Field(default="", max_length=200)


class WritingReviewRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=400_000)
    audience: Literal["general", "academic", "business"] = "general"
    dialect: Literal["any", "en-GB", "en-US"] = "any"


class CloudProviderTestRequest(BaseModel):
    provider: str = Field(..., max_length=40)
    model: str | None = Field(default=None, max_length=120)


class PromptVersionRequest(BaseModel):
    """A new version of a stored prompt template."""

    content: str = Field(..., min_length=1, max_length=20_000)
    notes: str = Field(default="", max_length=500)


class ActivateVersionRequest(BaseModel):
    version: int = Field(..., ge=1)


class RegisterModelRequest(BaseModel):
    """Record a served artifact version in the model registry."""

    name: str = Field(..., min_length=1, max_length=120)
    version: str = Field(..., min_length=1, max_length=60)
    kind: str = Field(..., min_length=1, max_length=60)
    path: str | None = Field(default=None, max_length=1_000)
    metrics: dict[str, Any] = Field(default_factory=dict)
    notes: str = Field(default="", max_length=500)
    stage: str = Field(default="staging", max_length=40)
    artifact_hash: str | None = Field(default=None, max_length=128)
    activate: bool = False


class ModelMetricsRequest(BaseModel):
    metrics: dict[str, Any] = Field(default_factory=dict)


class BatchWriteRequest(BaseModel):
    """A batch of rewrite requests run as one background job."""

    items: list[WriteRequest] = Field(..., min_length=1, max_length=50)


class RetrievalSearchRequest(BaseModel):
    """Hybrid search over the indexed document library."""

    query: str = Field(..., min_length=1, max_length=2_000)
    limit: int = Field(default=8, ge=1, le=50)
    document_ids: list[str] | None = Field(default=None, max_length=200)


class IndexRequest(BaseModel):
    """Index a single document (omit the id to rebuild the whole library)."""

    document_id: str | None = Field(default=None, max_length=64)
