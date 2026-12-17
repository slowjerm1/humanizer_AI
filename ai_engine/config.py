"""Writing configuration and mode profiles.

A mode is a configuration profile, not a separate model. The same shared
engine powers every mode; the profile only changes transformation rates and
preservation constraints, exactly as described in the HumaniseAI
architecture specification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class WritingMode(str, Enum):
    HUMAN_WRITTEN = "human_written"
    ACADEMIC = "academic"
    FORMAL = "formal"
    STANDARD = "standard"
    SIMPLE = "simple"
    FLOWING = "flowing"
    INFORMAL = "informal"
    FREE = "free"
    EXPAND = "expand"
    SHORTEN = "shorten"
    PARAPHRASE = "paraphrase"
    JOURNAL = "journal"
    LITERATURE_REVIEW = "literature_review"


class RewriteLevel(str, Enum):
    QUALITY = "quality"
    BALANCED = "balanced"
    MAX = "max"


class WritingLevel(str, Enum):
    DEFAULT = "default"
    EASY = "easy"
    FAIRLY_EASY = "fairly_easy"
    FAIRLY_DIFFICULT = "fairly_difficult"
    VERY_DIFFICULT = "very_difficult"


class Tone(str, Enum):
    FREE = "free"
    STANDARD = "standard"
    ACADEMIC = "academic"
    SIMPLE = "simple"
    FLOWING = "flowing"
    INFORMAL = "informal"
    FORMAL = "formal"
    EXPAND = "expand"
    SHORTEN = "shorten"


class LanguageConvention(str, Enum):
    BRITISH_ENGLISH = "british_english"
    AMERICAN_ENGLISH = "american_english"


class Register(str, Enum):
    """Which phrasing map a mode rewrites formulaic language into."""

    NEUTRAL = "neutral"
    FORMAL = "formal"
    CASUAL = "casual"
    SIMPLE = "simple"


@dataclass(frozen=True)
class ModeProfile:
    """Transformation rates for one writing mode.

    Rates alone are not enough to make modes distinct: two modes with different
    probabilities applied to the same text often produce identical output. Each
    profile therefore also selects its own phrasing register, sentence-shaping
    policy and length policy, which is what actually differentiates the modes.
    """

    description: str
    register: Register = Register.NEUTRAL
    sentence_policy: str = "balanced"
    length_policy: str = "neutral"
    ai_ism_rate: float = 0.0
    lexical_rate: float = 0.0
    contraction_rate: float = 0.0
    sentence_split_rate: float = 0.0
    transition_rate: float = 0.0
    paragraph_rate: float = 0.0
    shorten_rate: float = 0.0
    expand_rate: float = 0.0
    spelling_rate: float = 0.0


MODE_PROFILES: dict[WritingMode, ModeProfile] = {
    WritingMode.HUMAN_WRITTEN: ModeProfile(
        description="Natural expression, varied sentences, reduced formulaic phrasing.",
        register=Register.NEUTRAL,
        sentence_policy="vary",
        ai_ism_rate=1.0,
        lexical_rate=0.30,
        contraction_rate=0.60,
        sentence_split_rate=0.40,
        transition_rate=0.10,
        paragraph_rate=0.0,
        spelling_rate=1.0,
    ),
    WritingMode.ACADEMIC: ModeProfile(
        description="Scholarly register with terminology, citations and hedging preserved.",
        register=Register.FORMAL,
        sentence_policy="preserve",
        ai_ism_rate=0.55,
        lexical_rate=0.08,
        contraction_rate=0.0,
        sentence_split_rate=0.12,
        transition_rate=0.12,
        spelling_rate=1.0,
    ),
    WritingMode.FORMAL: ModeProfile(
        description="Professional, impersonal and precise language.",
        register=Register.FORMAL,
        sentence_policy="preserve",
        ai_ism_rate=0.5,
        lexical_rate=0.06,
        contraction_rate=0.0,
        sentence_split_rate=0.10,
        transition_rate=0.08,
        spelling_rate=1.0,
    ),
    WritingMode.STANDARD: ModeProfile(
        description="Neutral, conventional and broadly accessible language.",
        ai_ism_rate=0.8,
        lexical_rate=0.15,
        contraction_rate=0.15,
        sentence_split_rate=0.15,
        transition_rate=0.08,
        spelling_rate=1.0,
    ),
    WritingMode.SIMPLE: ModeProfile(
        description="Short sentences and everyday vocabulary for accessibility.",
        register=Register.SIMPLE,
        sentence_policy="split_long",
        ai_ism_rate=1.0,
        lexical_rate=0.42,
        contraction_rate=0.35,
        sentence_split_rate=0.45,
        transition_rate=0.05,
        spelling_rate=1.0,
    ),
    WritingMode.FLOWING: ModeProfile(
        description="Smooth connections and clear progression between ideas.",
        register=Register.NEUTRAL,
        sentence_policy="merge",
        ai_ism_rate=0.7,
        lexical_rate=0.12,
        contraction_rate=0.15,
        sentence_split_rate=0.30,
        transition_rate=0.45,
        paragraph_rate=0.15,
        spelling_rate=1.0,
    ),
    WritingMode.INFORMAL: ModeProfile(
        description="Conversational language with natural contractions.",
        register=Register.CASUAL,
        sentence_policy="balanced",
        ai_ism_rate=1.0,
        lexical_rate=0.28,
        contraction_rate=0.85,
        sentence_split_rate=0.20,
        transition_rate=0.05,
        spelling_rate=1.0,
    ),
    WritingMode.FREE: ModeProfile(
        description="Flexible writing guided by custom style instructions.",
        register=Register.NEUTRAL,
        sentence_policy="balanced",
        ai_ism_rate=0.55,
        lexical_rate=0.35,
        contraction_rate=0.40,
        sentence_split_rate=0.08,
        transition_rate=0.20,
        spelling_rate=1.0,
    ),
    WritingMode.EXPAND: ModeProfile(
        description="Develops ideas with connective and clarifying language.",
        length_policy="expand",
        ai_ism_rate=0.6,
        lexical_rate=0.10,
        contraction_rate=0.10,
        sentence_split_rate=0.10,
        transition_rate=0.35,
        expand_rate=0.35,
        spelling_rate=1.0,
    ),
    WritingMode.SHORTEN: ModeProfile(
        description="Condenses text by removing filler and redundant phrasing.",
        length_policy="shorten",
        ai_ism_rate=1.0,
        lexical_rate=0.05,
        contraction_rate=0.10,
        sentence_split_rate=0.0,
        shorten_rate=1.0,
        spelling_rate=1.0,
    ),
    WritingMode.JOURNAL: ModeProfile(
        description="Journal-ready scholarly prose with precise claims, cautious interpretation and citation preservation.",
        register=Register.FORMAL, sentence_policy="preserve", ai_ism_rate=0.35, lexical_rate=0.05,
        contraction_rate=0.0, sentence_split_rate=0.08, transition_rate=0.08, spelling_rate=1.0,
    ),
    WritingMode.LITERATURE_REVIEW: ModeProfile(
        description="Critical literature-review prose that foregrounds comparison, methodological appraisal, evidence gaps and synthesis.",
        register=Register.FORMAL, sentence_policy="preserve", ai_ism_rate=0.2, lexical_rate=0.04,
        contraction_rate=0.0, sentence_split_rate=0.05, transition_rate=0.06, spelling_rate=1.0,
    ),
    WritingMode.PARAPHRASE: ModeProfile(
        description="Rewords sentences while preserving the original meaning.",
        register=Register.NEUTRAL,
        sentence_policy="restructure",
        ai_ism_rate=0.75,
        lexical_rate=0.45,
        contraction_rate=0.15,
        sentence_split_rate=0.55,
        transition_rate=0.10,
        spelling_rate=1.0,
    ),
}

TONE_TO_MODE = {
    Tone.STANDARD: WritingMode.STANDARD,
    Tone.ACADEMIC: WritingMode.ACADEMIC,
    Tone.SIMPLE: WritingMode.SIMPLE,
    Tone.FLOWING: WritingMode.FLOWING,
    Tone.INFORMAL: WritingMode.INFORMAL,
    Tone.FORMAL: WritingMode.FORMAL,
    Tone.EXPAND: WritingMode.EXPAND,
    Tone.SHORTEN: WritingMode.SHORTEN,
}

REWRITE_MULTIPLIER = {
    RewriteLevel.QUALITY: 0.65,
    RewriteLevel.BALANCED: 1.0,
    RewriteLevel.MAX: 1.35,
}

WRITING_LEVEL_MODIFIERS = {
    WritingLevel.DEFAULT: (1.0, 1.0),
    WritingLevel.EASY: (1.4, 1.5),
    WritingLevel.FAIRLY_EASY: (1.2, 1.25),
    WritingLevel.FAIRLY_DIFFICULT: (0.7, 0.5),
    WritingLevel.VERY_DIFFICULT: (0.4, 0.2),
}


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


@dataclass
class WritingConfig:
    """Validated writing request configuration."""

    mode: WritingMode = WritingMode.HUMAN_WRITTEN
    custom_style: bool = False
    custom_instructions: str = ""
    rewrite_level: RewriteLevel = RewriteLevel.BALANCED
    writing_level: WritingLevel = WritingLevel.DEFAULT
    tone: Tone = Tone.FREE
    language: LanguageConvention = LanguageConvention.BRITISH_ENGLISH
    preserve_meaning: bool = True
    preserve_citations: bool = True
    preserve_structure: bool = True
    preserve_technical_terms: bool = True
    seed: int = 42
    lexicon_path: str | None = None
    use_asset_lexicon: bool = True
    # Optional local LLM (Ollama). Deterministic engine remains the default.
    use_local_llm: bool = False
    llm_model: str | None = None
    llm_provider: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.mode = WritingMode(self.mode)
        self.rewrite_level = RewriteLevel(self.rewrite_level)
        self.writing_level = WritingLevel(self.writing_level)
        self.tone = Tone(self.tone)
        self.language = LanguageConvention(self.language)
        if not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        if self.llm_model:
            self.extra["llm_model"] = self.llm_model
        if self.llm_provider:
            self.extra["llm_provider"] = self.llm_provider

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("mode", "rewrite_level", "writing_level", "tone", "language"):
            data[key] = data[key].value if hasattr(data[key], "value") else data[key]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> WritingConfig:
        if not data:
            return cls()
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        payload = {k: v for k, v in data.items() if k in allowed}
        return cls(**payload)

    def policy(self) -> dict[str, str]:
        """The mode's register and shaping policy, after any tone override."""
        profile = self.base_profile()
        return {
            "register": profile.register.value,
            "sentence_policy": profile.sentence_policy,
            "length_policy": profile.length_policy,
        }

    def base_profile(self) -> ModeProfile:
        """Profile after applying a tone override, before level modifiers."""
        if self.tone != Tone.FREE:
            return MODE_PROFILES[TONE_TO_MODE[self.tone]]
        return MODE_PROFILES[self.mode]

    def effective_rates(self) -> dict[str, float]:
        """Resolve mode, tone, writing level and intensity into final rates."""
        profile = self.base_profile()
        lexical_mod, split_mod = WRITING_LEVEL_MODIFIERS[self.writing_level]
        intensity = REWRITE_MULTIPLIER[self.rewrite_level]
        rates = {
            "ai_ism": profile.ai_ism_rate * intensity,
            "lexical": profile.lexical_rate * lexical_mod * intensity,
            "contraction": profile.contraction_rate * intensity,
            "sentence_split": profile.sentence_split_rate * split_mod * intensity,
            "transition": profile.transition_rate * intensity,
            "paragraph": profile.paragraph_rate * intensity,
            "shorten": profile.shorten_rate * intensity,
            "expand": profile.expand_rate * intensity,
            "spelling": profile.spelling_rate,
        }
        if self.preserve_meaning:
            rates["lexical"] *= 0.85
            rates["shorten"] *= 0.7
        if self.custom_style and self.custom_instructions:
            rates = _apply_custom_instructions(rates, self.custom_instructions)
        return {key: _clamp(value) for key, value in rates.items()}


def _apply_custom_instructions(rates: dict[str, float], instructions: str) -> dict[str, float]:
    """Interpret a small, documented set of free-text style instructions.

    This is deliberately rule-based: no external model is consulted. Unknown
    instructions are ignored rather than guessed at.
    """
    text = instructions.lower()
    if "no contraction" in text or "avoid contraction" in text or "formal" in text:
        rates["contraction"] = 0.0
    if "short sentence" in text or "shorter sentence" in text:
        rates["sentence_split"] = max(rates["sentence_split"], 0.5)
    if "simple" in text or "plain" in text:
        rates["lexical"] = max(rates["lexical"], 0.35)
        rates["sentence_split"] = max(rates["sentence_split"], 0.35)
    if "no spelling" in text or "keep spelling" in text or "preserve spelling" in text:
        rates["spelling"] = 0.0
    if "no transition" in text or "avoid transition" in text:
        rates["transition"] = 0.0
    return rates
