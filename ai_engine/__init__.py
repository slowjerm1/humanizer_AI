"""HumaniseAI local writing engine.

No third-party LLM, API key or network connection is required for writing,
transformation, detection or quality-assurance operations.
"""

from ai_engine.config import (
    LanguageConvention,
    RewriteLevel,
    Tone,
    WritingConfig,
    WritingLevel,
    WritingMode,
)
from ai_engine.engine import WritingEngine, WritingResult, build_engine
from ai_engine.lexicon import Lexicon, load_lexicon

__all__ = [
    "LanguageConvention",
    "Lexicon",
    "RewriteLevel",
    "Tone",
    "WritingConfig",
    "WritingEngine",
    "WritingLevel",
    "WritingMode",
    "WritingResult",
    "build_engine",
    "load_lexicon",
]

__version__ = "0.1.0"