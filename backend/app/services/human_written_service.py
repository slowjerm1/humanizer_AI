"""Human-Written mode service.

This is a configuration profile on the shared writing engine, not a
separate model or detector. Its goal is natural, clear writing; it does not
optimise for or promise any particular detector outcome.
"""

from __future__ import annotations

from backend.app.schemas.models import WriteRequest
from backend.app.services.writing_service import write


def humanize(request: WriteRequest) -> dict:
    return write(request, mode_override="human_written")