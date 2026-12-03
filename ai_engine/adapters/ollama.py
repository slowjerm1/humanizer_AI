"""Ollama local LLM adapter.

Uses the local Ollama HTTP API (default http://127.0.0.1:11434).
No cloud calls are made. The adapter is optional and falls back cleanly
when Ollama is not running or the requested model is missing.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any

from ai_engine.adapters.base import WritingAdapter
from ai_engine.config import WritingConfig, WritingMode
from ai_engine.engine import WritingResult
from ai_engine.transforms import Change

logger = logging.getLogger(__name__)

DEFAULT_HOST = os.environ.get("HUMANISEAI_OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("HUMANISEAI_OLLAMA_MODEL", "qwen2.5:14b")


def ollama_available(host: str | None = None, timeout: float = 1.5) -> bool:
    host = (host or DEFAULT_HOST).rstrip("/")
    try:
        req = urllib.request.Request(f"{host}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _list_models(host: str) -> list[str]:
    try:
        req = urllib.request.Request(f"{host.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            return [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
    except Exception:
        return []


def _chat(host: str, model: str, messages: list[dict], options: dict | None = None) -> str:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": options or {"temperature": 0.4, "num_predict": 2048},
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        return (payload.get("message") or {}).get("content", "").strip()


MODE_INSTRUCTIONS = {
    WritingMode.JOURNAL: (
        "Edit for a peer-reviewed journal manuscript. Use precise, economical scholarly prose; "
        "make claims appropriately cautious; distinguish findings from interpretation; "
        "retain the author's argument, methods, results, limitations, citations and terminology. "
        "Do not invent evidence, references, statistics or journal requirements."
    ),
    WritingMode.LITERATURE_REVIEW: (
        "Revise as a critical literature review, not a sequence of article summaries. "
        "Where the supplied text supports it, synthesise and compare studies by theme, "
        "identify agreements and disagreements, appraise stated methods and limitations, "
        "evaluate the strength and relevance of evidence, and articulate evidenced gaps. "
        "Do not invent studies, findings, methodological weaknesses, citations or research gaps. "
        "Preserve all author-date citations and distinguish evidence from interpretation."
    ),
    WritingMode.HUMAN_WRITTEN: (
        "Rewrite the text so it sounds naturally human-written. "
        "Vary sentence length and rhythm, reduce formulaic academic phrasing, "
        "prefer everyday but precise vocabulary, and keep the original meaning."
    ),
    WritingMode.ACADEMIC: (
        "Rewrite in a clear scholarly academic register. "
        "Use appropriate hedging, precise terminology, and formal but readable prose. "
        "Preserve all citations, numbers, and technical terms exactly."
    ),
    WritingMode.PARAPHRASE: (
        "Paraphrase the text thoroughly while preserving every fact, number, "
        "citation and technical term. Change sentence structure where helpful."
    ),
    WritingMode.FORMAL: (
        "Rewrite in a formal professional register. Avoid contractions and "
        "colloquial language. Keep meaning and terminology intact."
    ),
    WritingMode.SIMPLE: (
        "Rewrite using shorter sentences and simpler vocabulary while keeping "
        "the original meaning and all facts."
    ),
}


def _build_prompt(text: str, config: WritingConfig) -> str:
    mode = config.mode
    instruction = MODE_INSTRUCTIONS.get(
        mode,
        "Rewrite the text to improve clarity and naturalness while preserving meaning.",
    )
    if config.custom_instructions:
        instruction += f" Additional style guidance: {config.custom_instructions.strip()}"

    constraints = [
        "Do not add new facts, claims, or information.",
        "Preserve all numbers, percentages, dates, citations, and proper names exactly.",
        "Preserve technical terms and acronyms.",
        "Output only the rewritten text. No preamble, no explanation, no quotes around the result.",
    ]
    if config.preserve_structure:
        constraints.append("Preserve the original paragraph and list structure where possible.")

    return (
        f"{instruction}\n\n"
        + "\n".join(f"- {c}" for c in constraints)
        + f"\n\nText to rewrite:\n\n{text}"
    )


class OllamaAdapter(WritingAdapter):
    name = "Ollama Local LLM"
    third_party_llm = False  # runs entirely on the user's machine

    def __init__(
        self,
        host: str | None = None,
        model: str | None = None,
        temperature: float = 0.4,
    ) -> None:
        self.host = (host or DEFAULT_HOST).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.temperature = temperature

    def available(self) -> bool:
        return ollama_available(self.host)

    def status(self) -> dict:
        models = _list_models(self.host) if self.available() else []
        return {
            "name": self.name,
            "third_party_llm": False,
            "available": self.available(),
            "host": self.host,
            "default_model": self.model,
            "models": models,
        }

    def process(self, text: str, config: WritingConfig) -> WritingResult:
        if not text or not text.strip():
            return WritingResult(
                original=text,
                text=text,
                config=config.to_dict(),
                warnings=["Input was empty; nothing to transform."],
            )

        model = config.extra.get("llm_model") or self.model
        prompt = _build_prompt(text, config)

        try:
            revised = _chat(
                self.host,
                model,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": self.temperature,
                    "num_predict": max(512, min(4096, len(text.split()) * 3)),
                },
            )
            if not revised:
                raise RuntimeError("Empty response from Ollama")
        except Exception as exc:
            logger.warning("Ollama rewrite failed (%s); caller should fall back", exc)
            raise

        # Minimal change log so the API stays consistent
        changes = [
            Change(
                transform="ollama_rewrite",
                source="(original)",
                target="(local llm rewrite)",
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
