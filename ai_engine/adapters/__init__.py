"""Optional local open-weight model adapters.

The deterministic WritingEngine remains the default. Adapters implement the
same process(text, config) interface so they can be swapped without changing
the API or writing modes.
"""

from ai_engine.adapters.base import WritingAdapter
from ai_engine.adapters.cloud import (
    CloudAdapter,
    cloud_available,
    provider_catalogue,
    test_provider,
)
from ai_engine.adapters.ollama import OllamaAdapter, ollama_available

__all__ = [
    "WritingAdapter",
    "OllamaAdapter",
    "ollama_available",
    "CloudAdapter",
    "provider_catalogue",
    "cloud_available",
    "test_provider",
]
