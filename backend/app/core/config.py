"""Application settings resolved from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


@dataclass(frozen=True)
class Settings:
    app_name: str = "HumaniseAI"
    version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    debug: bool = os.environ.get("HUMANISEAI_DEBUG", "0") == "1"
    data_dir: Path = _path("HUMANISEAI_DATA_DIR", "data")
    storage_dir: Path = _path("HUMANISEAI_STORAGE_DIR", "storage")
    model_dir: Path = _path("HUMANISEAI_MODEL_DIR", "models")
    database_path: Path = _path("HUMANISEAI_DATABASE", "storage/humaniseai.db")
    # Deep Humanize: an optional local generative model. Off by default, so the
    # shipped behaviour stays deterministic and dependency-free; enabling it is
    # an explicit opt-in to a model that runs on the same machine.
    llm_backend: str = os.environ.get("HUMANISEAI_LLM_BACKEND", "ollama").strip() or "ollama"
    llm_enabled: bool = os.environ.get("HUMANISEAI_LLM_ENABLED", "0") == "1"
    ollama_url: str = os.environ.get("HUMANISEAI_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    ollama_model: str = os.environ.get("HUMANISEAI_OLLAMA_MODEL", "qwen2.5:7b-instruct")
    llamacpp_url: str = os.environ.get(
        "HUMANISEAI_LLAMACPP_URL", "http://127.0.0.1:8080"
    ).rstrip("/")
    llamacpp_model: str = os.environ.get("HUMANISEAI_LLAMACPP_MODEL", "local")
    llm_timeout_seconds: float = float(os.environ.get("HUMANISEAI_LLM_TIMEOUT", "120"))
    llm_max_sentences: int = int(os.environ.get("HUMANISEAI_LLM_MAX_SENTENCES", "40"))
    llm_sentence_threshold: float = float(
        os.environ.get("HUMANISEAI_LLM_SENTENCE_THRESHOLD", "40")
    )
    llm_few_shot_examples: int = int(os.environ.get("HUMANISEAI_LLM_FEW_SHOT", "3"))
    max_upload_mb: int = int(os.environ.get("HUMANISEAI_MAX_UPLOAD_MB", "25"))
    sqlite_cache_mb: int = int(os.environ.get("HUMANISEAI_SQLITE_CACHE_MB", "16"))
    cache_enabled: bool = os.environ.get("HUMANISEAI_CACHE_ENABLED", "1") == "1"
    cache_ttl_seconds: int = int(os.environ.get("HUMANISEAI_CACHE_TTL_SECONDS", "604800"))
    cache_max_mb: int = int(os.environ.get("HUMANISEAI_CACHE_MAX_MB", "512"))
    cache_max_entries: int = int(os.environ.get("HUMANISEAI_CACHE_MAX_ENTRIES", "2000"))
    cache_min_chars: int = int(os.environ.get("HUMANISEAI_CACHE_MIN_CHARS", "200"))
    cache_min_bytes: int = int(os.environ.get("HUMANISEAI_CACHE_MIN_BYTES", "65536"))
    batch_workers: int = int(os.environ.get("HUMANISEAI_BATCH_WORKERS", "0"))
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.environ.get(
            "HUMANISEAI_CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000"
        ).split(",")
        if origin.strip()
    )

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.storage_dir, self.model_dir, self.database_path.parent):
            path.mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "documents").mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "reports").mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "cache").mkdir(parents=True, exist_ok=True)


settings = Settings()