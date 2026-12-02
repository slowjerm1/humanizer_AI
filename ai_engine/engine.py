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
from ai_engine.config import LanguageConvention, Register, WritingConfig
from ai_engine.lexicon import Lexicon, load_lexicon
from ai_engine.textutils import is_probable_proper_noun, normalize_spacing, word_spans
from ai_engine.transforms import (
    ArticleAgreement,
    Change,
    ContextExpansion,
    Contraction,
    GrammarRepair,
    LexicalSubstitution,
    MarkerCleanup,
    ParagraphInsertion,
    PhraseSubstitution,
    SentenceMerge,
    SentenceRestructure,
    SentenceSplit,
    SpellingConvention,
    Transform,
    TransitionInsertion,
    WordinessReduction,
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


DEFAULT_CONDENSATIONS = {
    "a large number of": "many",
    "a significant number of": "many",
    "at the present time": "now",
    "at this point in time": "now",
    "despite the fact that": "although",
    "due to the fact that": "because",
    "for the purpose of": "to",
    "has the ability to": "can",
    "in order to": "to",
    "in spite of the fact that": "although",
    "in the event that": "if",
    "in the near future": "soon",
    "in close proximity to": "near",
    "with regard to": "about",
    "with respect to": "about",
}


class WritingEngine:
    """Shared, deterministic writing and transformation engine."""

    def __init__(self, lexicon: Lexicon | None = None) -> None:
        self.lexicon = lexicon or load_lexicon()
        self.ai_isms = resources.ai_isms()
        self.condensations = {**DEFAULT_CONDENSATIONS, **resources.condensations()}
        self.lexicon_variants = {
            "formal": resources.lexicon_formal(),
            "casual": resources.lexicon_casual(),
            "simple": resources.lexicon_simple(),
        }
        # Curated phrase bank wins over the legacy ai_isms files: it carries the
        # broader coverage and the same-word-class targets. Curated beats
        # learned, again.
        # The bank is the base and the register files win on conflict: each
        # register keeps its own voice for discourse markers ("Also," for
        # formal versus "Plus," for simple), which is what makes the modes
        # audible as different writers rather than different probabilities.
        # Discourse markers the writer chose deliberately. An identity entry
        # (phrase -> itself) tells the phrase substitution to leave it alone,
        # which is how "Furthermore," survives in academic prose while the same
        # marker is rewritten in casual prose.
        self.protected_markers: dict[str, set[str]] = {}
        self.registers = {
            Register.NEUTRAL.value: {
                **resources.phrase_bank("neutral"),
                **self.ai_isms,
            },
            Register.FORMAL.value: {
                **resources.phrase_bank("formal"),
                **resources.ai_isms_formal(),
            },
            # Academic shares the formal register but gets its own bank, so a
            # paper and a board memo do not come out word-for-word identical.
            Register.ACADEMIC.value: {
                **resources.phrase_bank("academic"),
                **resources.ai_isms_formal(),
            },
            Register.CASUAL.value: {
                **resources.phrase_bank("casual"),
                **resources.ai_isms_casual(),
            },
            Register.SIMPLE.value: {
                **resources.phrase_bank("simple"),
                **resources.ai_isms_simple(),
            },
        }
        for key, table in self.registers.items():
            self.protected_markers[key] = {
                phrase for phrase, target in table.items() if phrase == target.lower()
            }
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
        policy = config.policy()
        register_map = self.registers[policy["register"]]
        transforms: list[Transform] = []
        if rates["ai_ism"] > 0 and policy["length_policy"] != "shorten":
            transforms.append(
                PhraseSubstitution(
                    "ai_ism",
                    {
                        phrase: target
                        for phrase, target in register_map.items()
                        if phrase not in self.protected_markers.get(policy["register"], set())
                    },
                    rates["ai_ism"],
                    replace_all=True,
                )
            )
        if policy["length_policy"] == "shorten":
            # Condense verbose constructions first, then drop filler words.
            # The phrase bank runs first so a quantifier swap can be condensed
            # afterwards ("a large number of" -> "many", never "a lot of
            # amounts of").
            transforms.append(
                PhraseSubstitution(
                    "ai_ism", register_map, rates["ai_ism"], replace_all=True
                )
            )
            transforms.append(PhraseSubstitution("condense", self.condensations, 1.0))
        if policy["length_policy"] == "shorten":
            # Wordiness that survives the condensation map ("widely used by many
            # people") is trimmed here; every rewrite keeps the same facts.
            transforms.append(WordinessReduction(min(1.0, rates["shorten"] + 0.15)))
        if rates["shorten"] > 0 and policy["length_policy"] in {"neutral", "shorten"}:
            transforms.append(PhraseSubstitution("shorten", FILLERS, rates["shorten"]))
        if rates["lexical"] > 0:
            transforms.append(LexicalSubstitution(rates["lexical"], self.lexicon))
        # Register-specific vocabulary: formal modes upgrade everyday verbs,
        # simple/casual modes downgrade them. This is what makes the registers
        # readable as different voices rather than different probabilities.
        variant_key = {
            "academic": "formal",
            "formal": "formal",
            "casual": "casual",
            "simple": "simple",
        }.get(policy["register"])
        if variant_key and rates["lexical"] > 0:
            variant = self.lexicon_variants[variant_key]
            transforms.append(
                PhraseSubstitution("register_lexicon", variant, min(0.8, rates["lexical"] + 0.25),
                                   unique_targets=False)
            )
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
        sentence_policy = policy["sentence_policy"]
        if sentence_policy == "restructure" and rates["sentence_split"] > 0:
            # Paraphrase changes sentence shape, not just wording.
            transforms.append(SentenceRestructure(max(rates["sentence_split"], 0.45)))
        elif sentence_policy == "vary" and rates["sentence_split"] > 0:
            # Human-written prose varies rhythm in both directions: long
            # sentences get cut, very short ones get joined.
            transforms.append(SentenceSplit(rates["sentence_split"], min_words=18))
            transforms.append(SentenceMerge(max(rates["sentence_split"], 0.3), max_words=10))
        elif sentence_policy == "merge" and rates["sentence_split"] > 0:
            # Merging is what defines this mode, so it runs even when the mode
            # sets no split rate.
            transforms.append(SentenceMerge(max(rates["sentence_split"], 0.45)))
        elif rates["sentence_split"] > 0:
            transforms.append(SentenceSplit(rates["sentence_split"]))
        if rates["transition"] > 0:
            transforms.append(TransitionInsertion(rates["transition"]))
        if policy["length_policy"] == "expand" and rates["expand"] > 0:
            transforms.append(ContextExpansion(rates["expand"]))
        if rates["paragraph"] > 0 and not config.preserve_structure:
            transforms.append(ParagraphInsertion(rates["paragraph"]))
        # Runs last: substitutions can leave stacked openers and can change the
        # article a word needs ("a issue" -> "an issue").
        transforms.append(MarkerCleanup())
        transforms.append(ArticleAgreement())
        # Fix defects the rewrite can expose ("the practise", "a issue",
        # doubled words) before the text is returned.
        if config.repair_grammar:
            transforms.append(GrammarRepair())
        return transforms

    def _process_segment(self, text: str, config: WritingConfig, rates: dict[str, float]) -> WritingResult:
        spans = self._protected_spans(text, config)
        masked, restore = self._mask(text, spans)
        changes: list[Change] = []
        # The mode and register participate in the seed: without them, two
        # modes with similar rates made the *same* random picks and produced
        # byte-identical output, which is exactly the "switching modes does
        # nothing" complaint. Output stays fully deterministic per config.
        policy = config.policy()
        seed_material = (
            f"{config.seed}:{config.mode.value}:{policy['register']}:{policy['sentence_policy']}"
        )
        for transform in self._pipeline(config, rates):
            rng = random.Random(f"{seed_material}:{transform.name}")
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