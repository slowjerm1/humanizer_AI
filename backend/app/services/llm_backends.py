"""Local generative-model adapters for Deep Humanize.

Two backends, one protocol. Both speak to a server the user runs on their own
machine, so no text and no API key ever leaves it:

``ollama``    ``POST /api/chat`` on an Ollama daemon (default port 11434).
``llamacpp``  ``POST /v1/chat/completions`` on ``llama-server`` from
              llama.cpp (default port 8080), which exposes an
              OpenAI-compatible surface.

The adapters only do transport: build the request, send it, pull the generated
string out of the response, translate failures into one exception type. Prompt
construction lives in ``llm_prompts`` and orchestration in ``deep_service``, so
swapping or adding a backend never touches the prompts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from backend.app.core.config import settings


class LLMUnavailable(RuntimeError):
    """The configured local model server is not reachable or not usable."""


@dataclass
class LLMResult:
    text: str
    backend: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    @property
    def tokens(self) -> int | None:
        if self.prompt_tokens is None and self.completion_tokens is None:
            return None
        return (self.prompt_tokens or 0) + (self.completion_tokens or 0)


class LLMBackend(Protocol):
    name: str

    def generate(self, system: str, user: str, *, temperature: float = 0.8,
                 max_tokens: int = 700, seed: int | None = None) -> LLMResult:
        ...

    def health(self) -> dict[str, Any]:
        ...


def _post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    try:
        response = httpx.post(url, json=payload, timeout=timeout)
    except httpx.HTTPError as exc:  # connection refused, DNS, timeout
        raise LLMUnavailable(
            f"Could not reach {url}: {exc}. Is the local model server running?"
        ) from exc
    if response.status_code >= 400:
        detail = response.text.strip().replace("\n", " ")[:300]
        raise LLMUnavailable(f"{url} returned HTTP {response.status_code}: {detail}")
    try:
        return response.json()
    except json.JSONDecodeError as exc:
        raise LLMUnavailable(f"{url} did not return JSON: {response.text[:200]}") from exc


class OllamaBackend:
    """Ollama's native chat endpoint, which supports a real system message."""

    name = "ollama"

    def __init__(self, url: str | None = None, model: str | None = None) -> None:
        self.url = (url or settings.ollama_url).rstrip("/")
        self.model = model or settings.ollama_model

    def generate(self, system: str, user: str, *, temperature: float = 0.8,
                 max_tokens: int = 700, seed: int | None = None) -> LLMResult:
        options: dict[str, Any] = {"temperature": temperature, "num_predict": max_tokens}
        if seed is not None:
            options["seed"] = seed
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": options,
        }
        data = _post(f"{self.url}/api/chat", payload, settings.llm_timeout_seconds)
        message = data.get("message") or {}
        text = (message.get("content") or "").strip()
        if not text:
            raise LLMUnavailable("Ollama returned an empty message.")
        return LLMResult(
            text=text,
            backend=self.name,
            model=str(data.get("model", self.model)),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
        )

    def health(self) -> dict[str, Any]:
        try:
            response = httpx.get(f"{self.url}/api/tags", timeout=5.0)
            response.raise_for_status()
            models = [item.get("name", "") for item in response.json().get("models", [])]
            return {
                "backend": self.name,
                "ok": True,
                "url": self.url,
                "model": self.model,
                "model_present": any(
                    name == self.model or name.split(":")[0] == self.model.split(":")[0]
                    for name in models
                ),
                "available_models": models[:20],
            }
        except (httpx.HTTPError, ValueError) as exc:
            return {"backend": self.name, "ok": False, "url": self.url,
                    "model": self.model, "error": str(exc)}


class LlamaCppBackend:
    """``llama-server`` from llama.cpp, via its OpenAI-compatible route.

    llama.cpp builds vary in how strictly they validate ``response_format``.
    Asking for a JSON object is therefore a hint, not a contract: the raw
    response is tolerated as free text, and the caller parses whatever it gets.
    """

    name = "llamacpp"

    def __init__(self, url: str | None = None, model: str | None = None) -> None:
        self.url = (url or settings.llamacpp_url).rstrip("/")
        self.model = model or settings.llamacpp_model

    def generate(self, system: str, user: str, *, temperature: float = 0.8,
                 max_tokens: int = 700, seed: int | None = None) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        if seed is not None:
            payload["seed"] = seed
        data = _post(
            f"{self.url}/v1/chat/completions", payload, settings.llm_timeout_seconds
        )
        choices = data.get("choices") or []
        if not choices:
            raise LLMUnavailable("llama.cpp returned no choices.")
        text = ((choices[0].get("message") or {}).get("content") or "").strip()
        if not text:
            raise LLMUnavailable("llama.cpp returned an empty message.")
        usage = data.get("usage") or {}
        return LLMResult(
            text=text,
            backend=self.name,
            model=str(data.get("model", self.model)),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    def health(self) -> dict[str, Any]:
        try:
            response = httpx.get(f"{self.url}/health", timeout=5.0)
            body: dict[str, Any] = {}
            try:
                body = response.json()
            except ValueError:
                body = {}
            ok = response.status_code == 200
            return {"backend": self.name, "ok": ok, "url": self.url,
                    "model": self.model, "detail": body.get("status", "")}
        except httpx.HTTPError as exc:
            return {"backend": self.name, "ok": False, "url": self.url,
                    "model": self.model, "error": str(exc)}


BACKENDS: dict[str, type] = {
    "ollama": OllamaBackend,
    "llamacpp": LlamaCppBackend,
}


def get_backend(name: str | None = None) -> LLMBackend:
    key = (name or settings.llm_backend).strip().lower()
    if key in {"llama.cpp", "llama-cpp", "llama_cpp", "llama-server"}:
        key = "llamacpp"
    if key not in BACKENDS:
        raise LLMUnavailable(
            f"Unknown LLM backend '{name}'. Choose one of: {', '.join(BACKENDS)}."
        )
    return BACKENDS[key]()
