"""Paraphrasing service."""

from __future__ import annotations

from backend.app.schemas.models import WriteRequest
from backend.app.services.writing_service import write


def paraphrase(request: WriteRequest) -> dict:
    return write(request, mode_override="paraphrase")