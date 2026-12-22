"""Optional CrewAI multi-agent rewrite backend.

Two cooperating agents - a rewriting editor and a style reviewer - produce a
rewrite together: the editor drafts it, then the reviewer critiques the draft
and returns the final version. CrewAI is an agent *framework*, not a model, so
the crew is driven by the local Ollama server by default and nothing leaves the
machine.

Optional: requires the ``agents`` extra (``pip install 'humaniseai[agents]'``)
and a running Ollama server. When either is missing the adapter reports
``available: False`` and the writing service falls back to the deterministic
engine, so no caller needs to guard.
"""

from __future__ import annotations

import importlib.util
import logging
import os

from ai_engine.adapters.base import WritingAdapter
from ai_engine.adapters.ollama import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    _build_prompt,
    ollama_available,
)
from ai_engine.config import WritingConfig
from ai_engine.engine import WritingResult
from ai_engine.transforms import Change

logger = logging.getLogger(__name__)

DEFAULT_CREW_MODEL = os.environ.get("HUMANISEAI_CREW_MODEL", DEFAULT_MODEL)


def crew_available() -> bool:
    """True when the optional CrewAI framework is importable."""
    return importlib.util.find_spec("crewai") is not None


def _litellm_model(model: str) -> str:
    """CrewAI drives models through LiteLLM; a bare name means local Ollama."""
    return model if "/" in model else f"ollama/{model}"


def _build_llm(model: str, base_url: str):
    """Create a CrewAI ``LLM``, tolerating versions that lack the class."""
    try:
        from crewai import LLM

        return LLM(model=model, base_url=base_url, temperature=0.6)
    except Exception:  # noqa: BLE001 - older CrewAI accepts the model string
        return model


class CrewAdapter(WritingAdapter):
    """Rewrite via a two-agent CrewAI crew running on the local Ollama server."""

    name = "CrewAI Multi-Agent"
    third_party_llm = False  # the default crew runs entirely on this machine
    is_generative_llm = True

    def __init__(self, host: str | None = None, model: str | None = None) -> None:
        self.host = (host or DEFAULT_HOST).rstrip("/")
        self.model = model or DEFAULT_CREW_MODEL

    def available(self) -> bool:
        return crew_available() and ollama_available(self.host)

    def status(self) -> dict:
        return {
            "name": self.name,
            "third_party_llm": False,
            "installed": crew_available(),
            "available": self.available(),
            "host": self.host,
            "default_model": self.model,
            "install": "pip install 'humaniseai[agents]'",
        }

    def process(self, text: str, config: WritingConfig) -> WritingResult:
        if not text or not text.strip():
            return WritingResult(
                original=text,
                text=text,
                config=config.to_dict(),
                warnings=["Input was empty; nothing to transform."],
            )
        if not crew_available():
            raise RuntimeError("CrewAI is not installed")
        model = config.extra.get("llm_model") or self.model
        try:
            revised = self._run_crew(text, config, model)
        except Exception as exc:  # noqa: BLE001 - caller fails over to the next engine
            logger.warning("CrewAI rewrite failed (%s); caller should fall back", exc)
            raise
        if not revised:
            raise RuntimeError("Empty response from CrewAI")
        return WritingResult(
            original=text,
            text=revised,
            config=config.to_dict(),
            changes=[
                Change(
                    transform="crewai_rewrite",
                    source="(original)",
                    target="(multi-agent rewrite)",
                    count=1,
                )
            ],
            warnings=[],
        )

    def _run_crew(self, text: str, config: WritingConfig, model: str) -> str:
        # LiteLLM routes ``ollama/<model>`` to the local server.
        os.environ.setdefault("OLLAMA_API_BASE", self.host)
        from crewai import Agent, Crew, Process, Task

        llm = _build_llm(_litellm_model(model), self.host)
        instruction = _build_prompt(text, config)
        editor = Agent(
            role="Rewriting editor",
            goal="Rewrite the text exactly as instructed, preserving every fact.",
            backstory=(
                "You are a precise line editor. You rewrite prose without ever "
                "adding, removing or altering facts, numbers, citations or names."
            ),
            llm=llm,
            verbose=False,
            allow_delegation=False,
        )
        reviewer = Agent(
            role="Style reviewer",
            goal="Return the editor's draft, polished and free of AI tells.",
            backstory=(
                "You review a rewrite against the brief and hand back only the "
                "final text - no commentary, no summary, no quotes."
            ),
            llm=llm,
            verbose=False,
            allow_delegation=False,
        )
        draft = Task(
            description=instruction,
            expected_output="The rewritten text only.",
            agent=editor,
        )
        review = Task(
            description=(
                "Review the editor's rewrite. Fix any remaining formulaic or "
                "robotic phrasing while keeping every fact identical. Return only "
                "the final rewritten text, with no preamble."
            ),
            expected_output="The final rewritten text only.",
            agent=reviewer,
            context=[draft],
        )
        crew = Crew(
            agents=[editor, reviewer],
            tasks=[draft, review],
            process=Process.sequential,
            verbose=False,
        )
        return str(crew.kickoff()).strip()
