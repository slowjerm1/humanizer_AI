"""Abstract writing adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ai_engine.config import WritingConfig
from ai_engine.engine import WritingResult


class WritingAdapter(ABC):
    """Common interface for deterministic and local-LLM writers."""

    name: str = "adapter"
    third_party_llm: bool = False
    is_generative_llm: bool = False

    @abstractmethod
    def process(self, text: str, config: WritingConfig) -> WritingResult:
        """Rewrite text according to the given configuration."""

    def available(self) -> bool:
        """Return True when this adapter can be used right now."""
        return True

    def status(self) -> dict:
        return {
            "name": self.name,
            "third_party_llm": self.third_party_llm,
            "available": self.available(),
        }
