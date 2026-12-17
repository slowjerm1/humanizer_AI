"""Application settings resolved from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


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
    max_upload_mb: int = int(os.environ.get("HUMANISEAI_MAX_UPLOAD_MB", "25"))
    sqlite_cache_mb: int = int(os.environ.get("HUMANISEAI_SQLITE_CACHE_MB", "16"))
    cache_enabled: bool = os.environ.get("HUMANISEAI_CACHE_ENABLED", "1") == "1"
    cache_ttl_seconds: int = int(os.environ.get("HUMANISEAI_CACHE_TTL_SECONDS", "604800"))
    cache_max_mb: int = int(os.environ.get("HUMANISEAI_CACHE_MAX_MB", "512"))
    cache_max_entries: int = int(os.environ.get("HUMANISEAI_CACHE_MAX_ENTRIES", "2000"))
    cache_min_chars: int = int(os.environ.get("HUMANISEAI_CACHE_MIN_CHARS", "200"))
    cache_min_bytes: int = int(os.environ.get("HUMANISEAI_CACHE_MIN_BYTES", "65536"))
    batch_workers: int = int(os.environ.get("HUMANISEAI_BATCH_WORKERS", "0"))
    # Optional local Ollama
    ollama_host: str = os.environ.get("HUMANISEAI_OLLAMA_HOST", "http://127.0.0.1:11434")
    ollama_model: str = os.environ.get("HUMANISEAI_OLLAMA_MODEL", "qwen2.5:7b")
    # Optional third-party cloud LLMs (free tiers). Empty keys disable them.
    cloud_llm_provider: str = os.environ.get("HUMANISEAI_CLOUD_PROVIDER", "groq")
    groq_api_key: str = os.environ.get("GROQ_API_KEY", "")
    openrouter_api_key: str = os.environ.get("OPENROUTER_API_KEY", "")
    gemini_api_key: str = os.environ.get("GEMINI_API_KEY", "")
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.environ.get(
            "HUMANISEAI_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000"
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
