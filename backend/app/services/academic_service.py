"""Academic writing mode service."""

from __future__ import annotations

from backend.app.schemas.models import WriteRequest
from backend.app.services.writing_service import write


def academic_write(request: WriteRequest) -> dict:
    request = request.model_copy(
        update={
            "preserve_citations": True,
            "preserve_technical_terms": True,
            "preserve_meaning": True,
        }
    )
    return write(request, mode_override="academic")