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
    max_upload_mb: int = int(os.environ.get("HUMANISEAI_MAX_UPLOAD_MB", "25"))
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


settings = Settings()