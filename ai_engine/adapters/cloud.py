"""Optional third-party cloud LLM writing adapter.

This adapter is entirely optional. Unlike the local Ollama adapter, which runs
on the user's own machine, this adapter sends the submitted text to a
third-party cloud API over the network: the text leaves the machine. Only use
it when the provider's API key is configured and the material is not
confidential.

The deterministic engine remains the default and works with no keys at all.
Supported free-tier providers are Groq, OpenRouter and Google AI Studio
(Gemini), reached through their OpenAI-compatible chat completion endpoints.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Any

from ai_engine.adapters.base import WritingAdapter
from ai_engine.adapters.ollama import _build_prompt
from ai_engine.config import WritingConfig
from ai_engine.engine import WritingResult
from ai_engine.transforms import Change

logger = logging.getLogger(__name__)

CLOUD_PROVIDERS: dict[str, dict[str, Any]] = {
    "groq": {
        "label": "Groq (free tier, fastest)",
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "api_key_env": "GROQ_API_KEY",
        "default_model": "openai/gpt-oss-20b",
        "models": ["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
        "note": "Free tier is capped at 10 requests/min and 100 requests/day from 14 Dec 2026.",
    },
    "openrouter": {
        "label": "OpenRouter (free models)",
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "api_key_env": "OPENROUTER_API_KEY",
        "default_model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "models": [
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "meta/muse-ember-1.1:free",
            "liquid/lfm-3-1.7b:free",
        ],
        "note": "Free models use the ':free' suffix and rotate often; check with Test connection, or paste any model id.",
    },
    "gemini": {
        "label": "Google AI Studio (Gemini)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "api_key_env": "GEMINI_API_KEY",
        "default_model": "gemini-flash-latest",
        "models": ["gemini-flash-latest", "gemini-flash-lite-latest"],
        "note": "Generous permanent free tier, no credit card required.",
    },
}

DEFAULT_PROVIDER = os.environ.get("HUMANISEAI_CLOUD_PROVIDER", "groq")


def _call_timeout(default: float = 60.0) -> float:
    """Per-request cloud timeout, overridable via HUMANISEAI_CLOUD_TIMEOUT.

    Kept bounded so a slow or queued free model fails over to the next engine
    instead of hanging the request; the writer chain handles the fallback.
    """
    try:
        value = float(os.environ.get("HUMANISEAI_CLOUD_TIMEOUT", "") or default)
    except ValueError:
        return default
    return value if value > 0 else default


# Some providers (e.g. Groq behind Cloudflare) reject the default
# "Python-urllib/x.y" agent with HTTP 403, so always send a real one.
USER_AGENT = "HumaniseAI/0.1 (+https://local.humaniseai)"


def _resolve_provider(provider: str | None) -> str:
    resolved = (provider or "").strip() or DEFAULT_PROVIDER
    if resolved not in CLOUD_PROVIDERS:
        raise ValueError(f"Unknown cloud LLM provider: {resolved!r}")
    return resolved


def _key_set(env_name: str) -> bool:
    return bool(os.environ.get(env_name, "").strip())


def provider_catalogue() -> list[dict]:
    """Describe every cloud provider and whether its API key is configured."""
    order = sorted(CLOUD_PROVIDERS, key=lambda pid: (pid != "groq", pid))
    return [
        {
            "id": pid,
            "label": CLOUD_PROVIDERS[pid]["label"],
            "configured": _key_set(CLOUD_PROVIDERS[pid]["api_key_env"]),
            "api_key_env": CLOUD_PROVIDERS[pid]["api_key_env"],
            "default_model": CLOUD_PROVIDERS[pid]["default_model"],
            "models": list(CLOUD_PROVIDERS[pid]["models"]),
            "note": CLOUD_PROVIDERS[pid]["note"],
        }
        for pid in order
    ]


def cloud_available(provider: str | None = None) -> bool:
    """True when the resolved provider's API key environment variable is set."""
    try:
        resolved = _resolve_provider(provider)
    except ValueError:
        return False
    return _key_set(CLOUD_PROVIDERS[resolved]["api_key_env"])


def test_provider(
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout: float = 30,
) -> dict:
    """Make one minimal live call to check a provider's key actually works."""
    resolved = _resolve_provider(provider)
    spec = CLOUD_PROVIDERS[resolved]
    key = (api_key if api_key is not None else os.environ.get(spec["api_key_env"], "")).strip()
    chosen = model or spec["default_model"]
    if not key:
        return {
            "ok": False,
            "provider": resolved,
            "model": chosen,
            "message": f"{spec['api_key_env']} is not set.",
        }
    try:
        base = spec["base_url"]
        data = json.dumps(
            {
                "model": chosen,
                "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
                "stream": False,
                "temperature": 0.0,
                "max_tokens": 5,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            base,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            json.loads(resp.read().decode("utf-8"))
        return {"ok": True, "provider": resolved, "model": chosen, "message": "Connection succeeded."}
    except Exception as exc:  # noqa: BLE001 - report any failure to the caller
        return {
            "ok": False,
            "provider": resolved,
            "model": chosen,
            "message": f"Connection failed: {exc}",
        }


def _chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    temperature: float,
) -> str:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": temperature,
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base_url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_call_timeout()) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError("Cloud LLM response contained no choices")
    content = (choices[0].get("message") or {}).get("content", "")
    if not content or not content.strip():
        raise RuntimeError("Cloud LLM response contained no content")
    return content.strip()


class CloudAdapter(WritingAdapter):
    third_party_llm = True
    is_generative_llm = True

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.6,
    ) -> None:
        self.provider = _resolve_provider(provider)
        spec = CLOUD_PROVIDERS[self.provider]
        self.model = model or spec["default_model"]
        self.api_key = api_key or os.environ.get(spec["api_key_env"], "")
        self.temperature = temperature
        self.name = f"Cloud LLM ({self.provider})"

    def available(self) -> bool:
        return bool(self.api_key) and self.provider in CLOUD_PROVIDERS

    def status(self) -> dict:
        spec = CLOUD_PROVIDERS[self.provider]
        return {
            **super().status(),
            "provider": self.provider,
            "provider_label": spec["label"],
            "model": self.model,
            "api_key_env": spec["api_key_env"],
            "note": spec["note"],
            "third_party_llm": True,
            "is_generative_llm": True,
        }

    def process(self, text: str, config: WritingConfig) -> WritingResult:
        if not text or not text.strip():
            return WritingResult(
                original=text,
                text=text,
                config=config.to_dict(),
                warnings=["Input was empty; nothing to transform."],
            )

        if not self.api_key:
            raise RuntimeError(
                f"No API key is set for cloud LLM provider '{self.provider}'. "
                f"Set the {CLOUD_PROVIDERS[self.provider]['api_key_env']} environment "
                "variable to enable this provider."
            )

        model = config.extra.get("llm_model") or self.model
        prompt = _build_prompt(text, config)

        try:
            revised = _chat(
                CLOUD_PROVIDERS[self.provider]["base_url"],
                self.api_key,
                model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
            )
            if not revised:
                raise RuntimeError("Empty response from cloud LLM")
        except Exception as exc:
            logger.warning("Cloud LLM rewrite failed (%s); caller should fall back", exc)
            raise

        changes = [
            Change(
                transform="cloud_rewrite",
                source="(original)",
                target="(cloud llm rewrite)",
                count=1,
            )
        ]
        return WritingResult(
            original=text,
            text=revised,
            config=config.to_dict(),
            changes=changes,
            warnings=[],
        )
