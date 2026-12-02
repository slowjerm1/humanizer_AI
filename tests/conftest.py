"""Test configuration: isolated data, storage and database per session."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="humaniseai-tests-"))
os.environ.setdefault("HUMANISEAI_DATA_DIR", str(_TMP / "data"))
os.environ.setdefault("HUMANISEAI_STORAGE_DIR", str(_TMP / "storage"))
os.environ.setdefault("HUMANISEAI_MODEL_DIR", str(_TMP / "models"))
os.environ.setdefault("HUMANISEAI_DATABASE", str(_TMP / "storage" / "test.db"))
(_TMP / "data").mkdir(parents=True, exist_ok=True)
(_TMP / "storage").mkdir(parents=True, exist_ok=True)
(_TMP / "models").mkdir(parents=True, exist_ok=True)

import pytest  # noqa: E402

from ai_engine.config import WritingConfig  # noqa: E402
from ai_engine.engine import build_engine  # noqa: E402
from ai_engine.lexicon import load_lexicon  # noqa: E402


@pytest.fixture()
def engine():
    return build_engine(load_lexicon(use_asset=False))


@pytest.fixture()
def config():
    return WritingConfig()