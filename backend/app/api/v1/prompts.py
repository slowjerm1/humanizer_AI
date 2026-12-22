"""Versioned prompt-registry endpoints.

Prompts are data, not code: each writing mode's instruction is stored, versioned
and activated through these routes, so a tone change can be made and rolled back
without editing and redeploying the writers.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.app.schemas.models import ActivateVersionRequest, PromptVersionRequest
from backend.app.services import prompt_service

router = APIRouter(tags=["prompts"])


@router.get("/prompts")
def list_prompts() -> dict:
    prompts = prompt_service.list_prompts()
    return {"prompts": prompts, "count": len(prompts)}


@router.get("/prompts/{name}")
def get_prompt(
    name: str,
    version: int | None = Query(default=None, ge=1),
) -> dict:
    prompt = prompt_service.get_prompt(name, version)
    if prompt is None:
        raise HTTPException(status_code=404, detail=f"No prompt named {name!r}")
    return prompt


@router.post("/prompts/{name}")
def create_prompt_version(name: str, request: PromptVersionRequest) -> dict:
    """Store a new active version of a prompt, keeping the previous ones."""
    try:
        return prompt_service.create_version(name, request.content, request.notes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/prompts/{name}/activate")
def activate_prompt_version(name: str, request: ActivateVersionRequest) -> dict:
    """Roll a prompt forward or back to a specific stored version."""
    try:
        return prompt_service.activate(name, request.version)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
