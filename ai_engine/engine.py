"""Shared writing engine.

The engine orchestrates configuration profiles, protected spans and
transformations. It is intentionally model-free: a local open-weight model
adapter can be added later behind the same interface without changing the
API or the writing modes.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from ai_engine import resources
from ai_engine.config import LanguageConvention, WritingConfig
from ai_engine.lexicon import Lexicon, load_lexicon
from ai_engine.textutils import is_probable_proper_noun, normalize_spacing, word_spans
from ai_engine.transforms import (
    Change,
    ContextExpansion,
    Contraction,
    LexicalSubstitution,
    ParagraphInsertion,
    PhraseSubstitution,
    SentenceSplit,
    SpellingConvention,
    Transform,
    TransitionInsertion,
)

FILLERS = {
    "very": "",
    "really": "",
    "extremely": "",
    "quite": "",
    "actually": "",
    "basically": "",
    "literally": "",
    "simply": "",
    "clearly": "",
    "obviously": "",
    "in fact": "",
    "of course": "",
    "needless to say": "",
    "it should be noted": "",
    "it goes without saying": "",
    "at the end of the day": "",
    "with all due respect": "",
}

CITATION_PATTERNS = [
    re.compile(r"\[(?:\d+[,\-\s]*)+\]"),
    re.compile(
        r"\([A-Z][\w'’\-]+(?:\s+et al\.)?(?:\s+(?:and|&)\s+[A-Z][\w'’\-]+)?,\s*\d{4}[a-z]?"
        r"(?:\s*[;,]\s*[A-Z][\w'’\-]+(?:\s+et al\.)?(?:\s+(?:and|&)\s+[A-Z][\w'’\-]+)?,"
        r"\s*\d{4}[a-z]?)*\)"
    ),
    re.compile(
        r"\([A-Z][A-Za-z'’\-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z'’\-]+)?,\s*\d{4}[a-z]?\)"
    ),
    re.compile(r"\\cite\{[^}]+\}"),
    re.compile(r"\bdoi:\s*\S+", re.IGNORECASE),
]

ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")
ALNUM_RE = re.compile(r"\b\w*\d\w*\b")
PROPER_SEQUENCE_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")


@dataclass
class WritingResult:
    original: str
    text: str
    config: dict
    changes: list[Change] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "original": self.original,
            "text": self.text,
            "config": self.config,
            "changes": [
                {
                    "transform": change.transform,
                    "source": change.source,
                    "target": change.target,
                    "count": change.count,
                }
                for change in self.changes
            ],
            "warnings": self.warnings,
        }


class WritingEngine:
    """Shared, deterministic writing and transformation engine."""

    def __init__(self, lexicon: Lexicon | None = None) -> None:
        self.lexicon = lexicon or load_lexicon()
        self.ai_isms = resources.ai_isms()
        self.contractions = resources.contractions()
        self.us_to_gb = resources.us_to_gb_spelling()
        self.gb_to_us = {value.lower(): key for key, value in self.us_to_gb.items()}

    # -- protected spans -------------------------------------------------
    def _protected_spans(self, text: str, config: WritingConfig) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        if config.preserve_citations:
            for pattern in CITATION_PATTERNS:
                spans.extend(match.span() for match in pattern.finditer(text))
        if config.preserve_technical_terms:
            spans.extend(match.span() for match in ACRONYM_RE.finditer(text))
            spans.extend(match.span() for match in ALNUM_RE.finditer(text))
            spans.extend(match.span() for match in PROPER_SEQUENCE_RE.finditer(text))
            for span in word_spans(text):
                if is_probable_proper_noun(text, span.start, span.text):
                    spans.append((span.start, span.end))
        if not spans:
            return []
        # Merge overlaps so placeholders are stable.
        merged: list[tuple[int, int]] = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        return merged

    def _mask(self, text: str, spans: list[tuple[int, int]]) -> tuple[str, dict[str, str]]:
        if not spans:
            return text, {}
        replacements = []
        restore: dict[str, str] = {}
        for index, (start, end) in enumerate(spans):
            placeholder = f"⟦{index}⟧"
            restore[placeholder] = text[start:end]
            replacements.append((start, end, placeholder))
        for start, end, placeholder in sorted(replacements, reverse=True):
            text = text[:start] + placeholder + text[end:]
        return text, restore

    @staticmethod
    def _restore(text: str, restore: dict[str, str]) -> str:
        for placeholder, original in restore.items():
            text = text.replace(placeholder, original)
        return text

    # -- pipeline --------------------------------------------------------
    def _pipeline(self, config: WritingConfig, rates: dict[str, float]) -> list[Transform]:
        transforms: list[Transform] = []
        if rates["ai_ism"] > 0:
            transforms.append(PhraseSubstitution("ai_ism", self.ai_isms, rates["ai_ism"]))
        if rates["shorten"] > 0:
            transforms.append(PhraseSubstitution("shorten", FILLERS, rates["shorten"]))
        if rates["lexical"] > 0:
            transforms.append(LexicalSubstitution(rates["lexical"], self.lexicon))
        if rates["contraction"] > 0:
            transforms.append(Contraction(self.contractions, rates["contraction"]))
        if rates["spelling"] > 0:
            if config.language == LanguageConvention.BRITISH_ENGLISH:
                transforms.append(
                    SpellingConvention(self.us_to_gb, rates["spelling"], "us_to_gb")
                )
            else:
                transforms.append(
                    SpellingConvention(self.gb_to_us, rates["spelling"], "gb_to_us")
                )
        if rates["sentence_split"] > 0:
            transforms.append(SentenceSplit(rates["sentence_split"]))
        if rates["transition"] > 0:
            transforms.append(TransitionInsertion(rates["transition"]))
        if rates["expand"] > 0:
            transforms.append(ContextExpansion(rates["expand"]))
        if rates["paragraph"] > 0 and not config.preserve_structure:
            transforms.append(ParagraphInsertion(rates["paragraph"]))
        return transforms

    def _process_segment(self, text: str, config: WritingConfig, rates: dict[str, float]) -> WritingResult:
        spans = self._protected_spans(text, config)
        masked, restore = self._mask(text, spans)
        changes: list[Change] = []
        for transform in self._pipeline(config, rates):
            rng = random.Random(f"{config.seed}:{transform.name}")
            result = transform.apply(masked, rng)
            masked = result.text
            changes.extend(result.changes)
        restored = self._restore(masked, restore)
        return WritingResult(
            original=text,
            text=normalize_spacing(restored),
            config=config.to_dict(),
            changes=changes,
        )

    def process(self, text: str, config: WritingConfig | None = None) -> WritingResult:
        config = config or WritingConfig()
        if not text or not text.strip():
            return WritingResult(
                original=text,
                text=text,
                config=config.to_dict(),
                warnings=["Input was empty; nothing to transform."],
            )
        rates = config.effective_rates()
        if config.preserve_structure:
            output_lines: list[str] = []
            all_changes: list[Change] = []
            for line in text.split("\n"):
                stripped = line.lstrip()
                is_structural = stripped.startswith(("#", "-", "*", ">", "|")) or bool(
                    re.match(r"^\d+[.)]\s", stripped)
                )
                if not line.strip() or is_structural:
                    output_lines.append(line)
                    continue
                result = self._process_segment(line, config, rates)
                output_lines.append(result.text)
                all_changes.extend(result.changes)
            return WritingResult(
                original=text,
                text="\n".join(output_lines),
                config=config.to_dict(),
                changes=all_changes,
            )
        return self._process_segment(text, config, rates)

    # -- convenience -----------------------------------------------------
    def humanize(self, text: str, config: WritingConfig | None = None) -> WritingResult:
        config = config or WritingConfig()
        config.mode = config.mode.HUMAN_WRITTEN
        return self.process(text, config)

    def paraphrase(self, text: str, config: WritingConfig | None = None) -> WritingResult:
        config = config or WritingConfig()
        config.mode = config.mode.PARAPHRASE
        return self.process(text, config)

    def academic(self, text: str, config: WritingConfig | None = None) -> WritingResult:
        config = config or WritingConfig()
        config.mode = config.mode.ACADEMIC
        return self.process(text, config)


def build_engine(lexicon: Lexicon | None = None) -> WritingEngine:
    return WritingEngine(lexicon=lexicon)