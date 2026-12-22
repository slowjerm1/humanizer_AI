"""Quality-evaluation endpoints.

Run the offline eval suite and list its built-in samples. The suite reports
measured numbers (determinism, preservation, quality, latency) and the observed
detector-score shift, which is descriptive rather than a target.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.app.services import eval_service

router = APIRouter(tags=["evals"])


@router.get("/evals/samples")
def samples() -> dict:
    return eval_service.list_samples()


@router.get("/evals/suite")
def suite(
    modes: str | None = Query(
        default=None,
        description="Comma-separated writing modes. Defaults to human_written,academic,paraphrase.",
    ),
    include_detector: bool = Query(default=True),
) -> dict:
    requested = [mode.strip() for mode in modes.split(",") if mode.strip()] if modes else None
    try:
        return eval_service.run_suite(requested, include_detector=include_detector)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
