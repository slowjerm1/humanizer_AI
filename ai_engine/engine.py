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
from ai_engine.config import (
    REWRITE_MULTIPLIER,
    LanguageConvention,
    Register,
    WritingConfig,
    WritingMode,
)
from ai_engine.lexicon import Lexicon, load_lexicon
from ai_engine.paraphrasing import ContextParaphrase
from ai_engine.synonyms import wordnet_available
from ai_engine.textutils import is_probable_proper_noun, normalize_spacing, word_spans
from ai_engine.transforms import (
    ArticleAgreement,
    Change,
    ContextExpansion,
    Contraction,
    LexicalSubstitution,
    MarkerCleanup,
    ParagraphInsertion,
    PhraseSubstitution,
    PosSynonymSubstitution,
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

# Share of stock phrases replaced by plain wording in each mode. Formal modes keep
# more of the original phrasing because their readers expect it.
PLAIN_PHRASE_RATE = {
    WritingMode.HUMAN_WRITTEN: 1.0,
    WritingMode.SIMPLE: 1.0,
    WritingMode.INFORMAL: 0.95,
    WritingMode.PARAPHRASE: 0.85,
    WritingMode.SHORTEN: 0.8,
    WritingMode.FREE: 0.7,
    WritingMode.STANDARD: 0.6,
    WritingMode.FLOWING: 0.5,
    WritingMode.ACADEMIC: 0.35,
    WritingMode.LITERATURE_REVIEW: 0.3,
    WritingMode.EXPAND: 0.3,
    WritingMode.JOURNAL: 0.25,
    WritingMode.FORMAL: 0.2,
}

# Words British English spells two ways depending on meaning: a computer "program"
# but a TV "programme", "the practice" but "to practise", a first "draft" but a
# cold "draught". Converting them blindly introduces a mistake.
AMBIGUOUS_US = frozenset({
    "check", "disk", "disks", "draft", "drafts", "drafted", "drafting", "license",
    "licenses", "meter", "meters", "practice", "practices", "program", "programs",
    "story", "stories", "tire", "tires", "curb", "curbs",
})

# British spellings with one clear American form. The reverse is not safe: a
# "check", "draft" or "program" may be right as it stands in British English.
GB_ONLY = {
    "practise": "practice", "practises": "practices", "programme": "program", "programmes": "programs",
    "metre": "meter", "metres": "meters", "tyre": "tire", "tyres": "tires", "licence": "license",
    "licences": "licenses", "cheque": "check", "cheques": "checks", "kerb": "curb", "kerbs": "curbs",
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
    "for the purpose of": "for",
    "has the ability to": "can",
    "in order to": "to",
    "in spite of the fact that": "although",
    "in the event that": "if",
    "in the near future": "soon",
    "in close proximity to": "near",
    "with regard to": "regarding",
    "with respect to": "regarding",
}


class WritingEngine:
    """Shared, deterministic writing and transformation engine."""

    def __init__(self, lexicon: Lexicon | None = None) -> None:
        self.lexicon = lexicon or load_lexicon()
        self.ai_isms = resources.ai_isms()
        self.plain_phrases = resources.plain_phrases()
        self.condensations = {**DEFAULT_CONDENSATIONS, **resources.condensations()}
        self.lexicon_variants = {
            "formal": resources.lexicon_formal(),
            "casual": resources.lexicon_casual(),
            "simple": resources.lexicon_simple(),
        }
        self.registers = {
            Register.NEUTRAL.value: self.ai_isms,
            Register.FORMAL.value: resources.ai_isms_formal(),
            Register.CASUAL.value: resources.ai_isms_casual(),
            Register.SIMPLE.value: resources.ai_isms_simple(),
        }
        self.contractions = resources.contractions()
        spelling = resources.us_to_gb_spelling()
        self.us_to_gb = {
            key: value for key, value in spelling.items() if key.lower() not in AMBIGUOUS_US
        }
        self.gb_to_us = {
            # "analyses" is usually the plural noun, which both spellings share.
            value.lower(): key for key, value in spelling.items()
            if value.lower() not in {"disc", "discs", "analyses", "paralyses", "catalyses"}
        } | GB_ONLY

    # -- protected spans -------------------------------------------------
    def _protected_spans(self, text: str, config: WritingConfig) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        if config.preserve_citations:
            for pattern in CITATION_PATTERNS:
                spans.extend(match.span() for match in pattern.finditer(text))
        # Words the writer froze are never touched, in any form they are typed.
        for term in config.extra.get("frozen_terms") or ():
            if str(term).strip():
                spans.extend(match.span() for match in
                             re.finditer(rf"(?<!\w){re.escape(str(term).strip())}(?!\w)", text, re.IGNORECASE))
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
        # Targeted rewrites use curated wording only. The statistical lexicon and
        # the formal word list swap words without checking their part of speech
        # ("the use of" -> "the employ of"), which is too risky for an edit the
        # user asked to make to one specific sentence.
        curated_only = bool(config.extra.get("curated_only"))
        if curated_only:
            # "also" is only an opener in some sentences; mid-sentence, the register
            # maps would give "it has plus grown" or "it has moreover grown".
            register_map = {key: value for key, value in register_map.items() if key != "also"}
            transforms.append(
                PhraseSubstitution("plain_phrases", self.plain_phrases, 1.0, unique_targets=False)
            )
        elif rates["ai_ism"] > 0:
            # The checked phrase table does most of the rewriting: whole stock
            # phrases can be replaced safely where single words often cannot.
            strength = PLAIN_PHRASE_RATE.get(config.mode, 0.6)
            strength = min(1.0, strength * REWRITE_MULTIPLIER[config.rewrite_level])
            transforms.append(
                PhraseSubstitution("plain_phrases", self.plain_phrases, strength,
                                   unique_targets=False)
            )
        if rates["ai_ism"] > 0:
            transforms.append(PhraseSubstitution("ai_ism", register_map, rates["ai_ism"]))
        if policy["length_policy"] == "shorten":
            # Condense verbose constructions first, then drop filler words.
            transforms.append(PhraseSubstitution("condense", self.condensations, 1.0))
        if policy["length_policy"] == "shorten":
            # Wordiness that survives the condensation map ("widely used by many
            # people") is trimmed here; every rewrite keeps the same facts.
            transforms.append(WordinessReduction(min(1.0, rates["shorten"] + 0.15)))
        if rates["shorten"] > 0 and policy["length_policy"] in {"neutral", "shorten"}:
            transforms.append(PhraseSubstitution("shorten", FILLERS, rates["shorten"]))
        if rates["lexical"] > 0 and not curated_only:
            transforms.append(LexicalSubstitution(rates["lexical"], self.lexicon))
            # WordNet widens coverage beyond the checked rewrite lexicon, but
            # only for the paraphrasing policies and only when the corpus is
            # installed. POS filtering keeps every swap grammatical.
            if wordnet_available() and policy["sentence_policy"] in {"restructure", "vary"}:
                transforms.append(PosSynonymSubstitution(min(0.3, rates["lexical"] * 0.5)))
        # Register-specific vocabulary: formal modes upgrade everyday verbs,
        # simple/casual modes downgrade them. This is what makes the registers
        # readable as different voices rather than different probabilities.
        use_variant = policy["register"] != "neutral" and not (
            curated_only and policy["register"] == "formal"
        )
        if use_variant and rates["lexical"] > 0:
            variant = self.lexicon_variants[policy["register"]]
            transforms.append(
                PhraseSubstitution("register_lexicon", variant, min(0.8, rates["lexical"] + 0.25),
                                   unique_targets=False)
            )
        paraphrase_rate = float(config.extra.get("paraphrase_rate") or 0)
        if paraphrase_rate > 0 and not curated_only:
            transforms.append(ContextParaphrase(min(1.0, paraphrase_rate), policy["register"]))
        if rates["contraction"] > 0:
            transforms.append(Contraction(self.contractions, rates["contraction"]))
        # Converting one sentence would leave the document with mixed spelling.
        if rates["spelling"] > 0 and not curated_only:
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
        if rates["transition"] > 0 and not config.extra.get("no_added_openers"):
            transforms.append(TransitionInsertion(rates["transition"]))
        if policy["length_policy"] == "expand" and rates["expand"] > 0:
            transforms.append(ContextExpansion(rates["expand"]))
        if rates["paragraph"] > 0 and not config.preserve_structure:
            transforms.append(ParagraphInsertion(rates["paragraph"]))
        # Runs last: substitutions can leave stacked openers and can change the
        # article a word needs ("a issue" -> "an issue").
        transforms.append(MarkerCleanup())
        transforms.append(ArticleAgreement())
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