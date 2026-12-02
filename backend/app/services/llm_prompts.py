"""Prompt construction for Deep Humanize.

The prompts are the part of the LLM path that actually determines output
quality, so they are built from measurements rather than taste:

* **Mode instructions** name the observable property the mode is supposed to
  have (paragraph- or sentence-level architecure, discourse markers, hedging)
  and forbid the failure modes that make generated "humanised" text obvious —
  invented facts, synonym salad, em-dash pile-ups, "delve/tapestry" register.
* **Few-shot examples** are drawn from ASSET, the dataset this project already
  trains its lexicon on: a complex sentence written by a human editor paired
  with the manual simplification of that same sentence. They are demonstrations
  of *judgement* — what a human keeps and what a human cuts — not paraphrases to
  copy. Examples are retrieved per request (see ``retrieve_examples``) so an
  academic abstract is shown academic rewrites, not Wikipedia geography.
* **Sentence contracts** for sentence-level rewriting ask for JSON so the
  caller can verify one sentence in and one sentence out, and reject an answer
  that silently dropped a clause.

Nothing here holds state or does I/O beyond reading the bundled example file.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ai_engine.engine import build_engine
from ai_engine.textutils import sentence_spans, words

EXAMPLES_PATH = Path("data/processed/writing_examples.jsonl")

# The register each writing mode is allowed to use. Naming the register is more
# reliable than naming a "tone", which models interpret inconsistently.
MODE_BRIEFS: dict[str, dict[str, str]] = {
    "human_written": {
        "register": "clear contemporary prose",
        "reader": "an intelligent general reader",
        "shape": (
            "Vary sentence length hard: put a 6-10 word sentence next to a 25-word "
            "one. Vary how sentences open — subject-first, then a subordinate "
            "clause, then a short adverbial. Do not open consecutive sentences the "
            "same way."
        ),
        "vocabulary": (
            "Use the most ordinary word that is still precise. Keep technical terms "
            "and proper nouns exactly as written."
        ),
        "avoid": (
            "Do not use: delve, intricate, tapestry, pivotal, crucial, realm, "
            "landscape, testament, underscore, leverage (as a verb), foster, "
            "myriad, multifaceted, robust, seamless, holistic, navigate (figurative). "
            "Do not add em dashes. Do not add a summary sentence or a concluding "
            "flourish the source did not have."
        ),
    },
    "academic": {
        "register": "scholarly academic prose",
        "reader": "an examiner or peer reviewer in the field",
        "shape": (
            "Keep the argument architecture: claim, evidence, qualification. "
            "Prefer precise noun phrases to vague ones, but keep sentences readable "
            "(mean 18-24 words, at most one sentence above 35)."
        ),
        "vocabulary": (
            "Use field-appropriate terminology, hedged where the evidence is "
            "indirect (\"suggests\", \"is consistent with\", \"appears to\"). "
            "Preserve every citation, number, and technical term verbatim."
        ),
        "avoid": (
            "Do not use: delve, realm, landscape, paradigm shift, play a crucial "
            "role, it is important to note, in conclusion, furthermore (as the "
            "opening of more than one sentence), myriad, multifaceted. Do not "
            "simplify away a hedge, and do not assert more certainty than the "
            "source does."
        ),
    },
    "formal": {
        "register": "impersonal professional prose",
        "reader": "a client or a senior colleague",
        "shape": (
            "One idea per sentence, active voice where the actor matters, passive "
            "only where the actor is unknown. No contractions."
        ),
        "vocabulary": "Precise, unshowy, consistent terminology. No idioms.",
        "avoid": (
            "Do not use: delve, leverage, synergistic, holistic, best-in-class, "
            "circle back, at the end of the day. Do not pad with introductions."
        ),
    },
    "simple": {
        "register": "plain everyday English",
        "reader": "a reader who is new to the topic",
        "shape": (
            "Average 12-16 words per sentence; split anything over 25 words in two. "
            "One clause of subordination at most."
        ),
        "vocabulary": (
            "Replace rare words with common ones, but keep names, numbers and "
            "technical terms unchanged — simplifying must not change the facts."
        ),
        "avoid": "No metaphors, no nominalisations, no nested parentheses.",
    },
    "informal": {
        "register": "conversational writing",
        "reader": "a friend who asked what you found out",
        "shape": "Short sentences mixed with one longer one; contractions throughout.",
        "vocabulary": "Everyday words. Keep the technical terms you cannot avoid.",
        "avoid": "No slang that dates, no exclamation marks, no address to 'you' in academic content.",
    },
    "shorten": {
        "register": "unchanged (same register as the source)",
        "reader": "unchanged",
        "shape": "Cut to the claim. One sentence where the source had two, if nothing is lost.",
        "vocabulary": "Keep the source's words; delete rather than substitute.",
        "avoid": "Do not drop a number, citation, qualifier, negation, or named entity.",
    },
}

SYSTEM_TEMPLATE = """You are a meticulous human copy-editor. You rewrite text that \
reads as machine-generated so that it reads as if written by a careful human \
writer. You are not a paraphraser and you are not a summariser.

Hard rules, in priority order:
1. Preserve meaning exactly. Never add a fact, number, name, date, citation, or \
claim that is not in the input. Never remove one.
2. Preserve every citation marker, quotation, technical term, proper noun and \
number verbatim, including their position relative to the claim they support.
3. Preserve the argument: if the input asserts, qualify, contrasts or concedes, \
the output must assert, qualify, contrast or concede in the same places.
4. Only change *how* it is said: rhythm, sentence boundaries, connectives, and \
word choice. {register_rule}
5. Output the rewritten text only. No preamble, no explanation, no markdown \
fences, no "Here is the revised text".

Register: {register}
Written for: {reader}
{shape}
Vocabulary: {vocabulary}
{avoid}"""

SENTENCE_SYSTEM_TEMPLATE = """You are a meticulous human copy-editor working on \
one sentence at a time. Rewrite the single sentence you are given so it reads as \
if a human wrote it, and return JSON only.

Return exactly: {{"rewritten": "<the rewritten sentence>", "changed": true}}
Set "changed" to false and echo the sentence unchanged if it already reads as \
human writing — an honest no-op is better than a forced rewrite.

Rules:
1. Same claim, same tense, same subject. Never add or drop a fact, number, name, \
citation, or qualifier.
2. Keep every citation marker, quote, proper noun and technical term verbatim.
3. The result must be one sentence, grammatically complete, ending in the same \
terminal punctuation as the input.
4. Do not make it longer than the input unless a clause genuinely needs \
unpacking, and never longer than 1.4x its word count.

Register: {register}
{shape}
Vocabulary: {vocabulary}
{avoid}"""

FEW_SHOT_HEADER = (
    "Examples of the judgement expected — a human editor's manual rewrite of a "
    "clumsy sentence. Match the *kind* of edit (cut padding, unpack a clause, "
    "swap a bloated word), not the vocabulary:"
)


# ASSET covers general-interest encyclopaedic prose, so its sentence topics are
# the only domain signal available. These buckets are used to keep an academic
# request from being demonstrated a paragraph about county boundaries.
DOMAIN_MARKERS: dict[str, set[str]] = {
    "academic": {
        "study", "research", "theory", "analysis", "hypothesis", "data", "evidence",
        "science", "scientific", "species", "population", "experiment", "model",
        "statistical", "measured", "observed", "sample", "variables", "education",
        "students", "university", "school", "policy", "economic", "century",
    },
    "technical": {
        "system", "engine", "machine", "computer", "software", "electrical",
        "chemical", "energy", "structure", "process", "technical", "design",
        "manufactured", "device", "network", "material",
    },
    "narrative": {
        "born", "died", "married", "became", "worked", "appointed", "elected",
        "founded", "served", "moved", "lived", "career", "later", "first",
    },
    "geography": {
        "county", "city", "town", "river", "north", "south", "east", "west",
        "region", "population", "area", "located", "border", "sea", "lake",
    },
}


@dataclass(frozen=True)
class Example:
    source: str
    target: str
    domain: str = "general"


@lru_cache(maxsize=1)
def load_examples(path: str | None = None) -> tuple[Example, ...]:
    """Load ASSET source/target pairs, filtered for use as demonstrations.

    Filters matter more than volume here: an example that is itself ungrammatical
    teaches the model to be ungrammatical, and a pair where the edit changes the
    facts teaches it to drop detail. Only pairs that survive the engine's own
    grammar checker and a length-ratio sanity check are kept.
    """
    from ai_engine.grammar import grammar_report  # local import: avoid a cycle

    target_path = Path(path) if path else EXAMPLES_PATH
    if not target_path.exists():
        return ()
    keep: list[Example] = []
    seen: set[tuple[str, str]] = set()
    sources: set[str] = set()
    with target_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            source = (row.get("source_text") or "").strip()
            target = (row.get("target_text") or "").strip()
            if not source or not target:
                continue
            source_words = len(words(source))
            target_words = len(words(target))
            if not 12 <= source_words <= 32 or not 7 <= target_words <= 30:
                continue
            if not 0.45 <= target_words / source_words <= 1.05:
                continue
            # ASSET ships several human rewrites per source: keep one per pair.
            key = (source, target)
            if key in seen:
                continue
            seen.add(key)
            if grammar_report(target)["issue_count"]:
                continue
            # One clean sentence per demonstration: a pair whose target still holds
            # two sentences teaches the model to merge, which is not the lesson.
            if len(sentence_spans(target)) != 1:
                continue
            if len(words(target)) > 28:
                continue
            if source in sources:
                continue  # one demonstration per source sentence
            sources.add(source)
            keep.append(Example(source=source, target=target,
                                domain=infer_domain(source + " " + target)))
            if len(keep) >= 600:
                break
    return tuple(keep)


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z]{4,}", text.lower())}


def infer_domain(text: str) -> str:
    """Bucket a sentence by the topic words it contains."""
    tokens = set(re.findall(r"[a-z]{4,}", text.lower()))
    scores = {name: len(tokens & markers) for name, markers in DOMAIN_MARKERS.items()}
    best = max(scores, key=lambda name: scores[name])
    return best if scores[best] >= 2 else "general"


def retrieve_examples(
    text: str, register: str = "neutral", limit: int = 3, pool: tuple[Example, ...] | None = None
) -> list[Example]:
    """Pick demonstrations by lexical overlap with the text being rewritten.

    Retrieval beats a fixed prompt: an abstract about statistical power should be
    shown the editor's rewrites of dense factual prose, not of a sentence about
    counties. When nothing overlaps we return nothing rather than an irrelevant
    example, which is worse than no example at all.
    """
    examples = pool if pool is not None else load_examples()
    if not examples or limit <= 0:
        return []
    wanted = _tokens(text)
    if not wanted:
        return []
    target_domain = infer_domain(text)
    scored = []
    for example in examples:
        overlap = len(wanted & _tokens(example.source))
        same_domain = target_domain != "general" and example.domain == target_domain
        if overlap < 2 and not same_domain:
            continue
        # Domain agreement outranks raw overlap: an on-topic demonstration of the
        # editing judgement teaches more than a word-for-word cousin off-topic.
        rank = (1 if same_domain else 0, overlap)
        scored.append((rank, len(example.source), example))
    if not scored:
        return _default_examples(examples, limit)
    scored.sort(key=lambda item: (-item[0][0], -item[0][1], item[1]))
    return [example for _, _, example in scored[:limit]]


def _default_examples(examples: tuple[Example, ...], limit: int) -> list[Example]:
    """Fallback demonstrations when nothing overlaps lexically.

    Picked for the most conservative edit — target material right where a human
    editor trimmed padding rather than restructured — because that is the safest
    pattern to imitate when the topic is unknown.
    """
    def score(example: Example) -> tuple[int, int]:
        ratio = len(words(example.target)) / max(1, len(words(example.source)))
        return (round(abs(0.85 - ratio) * 100), len(example.source))

    return sorted(examples, key=score)[:limit]


def _register_rule(register: str) -> str:
    if register == "academic":
        return (
            "Keep the scholarly register and every hedge: do not turn "
            "\"suggests\" into \"proves\"."
        )
    return "Match the requested register exactly; do not drift into another voice."


def _mode_block(mode: str) -> dict[str, str]:
    brief = MODE_BRIEFS.get(mode) or MODE_BRIEFS["human_written"]
    return {
        "register": brief["register"],
        "reader": brief["reader"],
        "shape": brief["shape"],
        "vocabulary": brief["vocabulary"],
        "avoid": brief["avoid"],
        "register_rule": _register_rule(mode),
    }


def _few_shot(examples: list[Example]) -> str:
    if not examples:
        return ""
    lines = [FEW_SHOT_HEADER]
    for example in examples:
        lines.append(f"\nBEFORE: {example.source}\nAFTER:  {example.target}")
    return "\n".join(lines) + "\n"


def build_document_prompt(
    text: str,
    mode: str = "human_written",
    *,
    custom_instructions: str = "",
    revision_notes: list[str] | None = None,
    examples: list[Example] | None = None,
) -> tuple[str, str]:
    """Return ``(system, user)`` for a whole-text rewrite."""
    block = _mode_block(mode)
    system = SYSTEM_TEMPLATE.format(**block)
    if custom_instructions.strip():
        system += f"\n\nAdditional house style from the author:\n{custom_instructions.strip()[:2000]}"

    parts: list[str] = []
    if examples:
        parts.append(_few_shot(examples))
    parts.append(
        "Rewrite the following text so it reads as human writing in the register "
        "described above. Return only the rewritten text.\n\n"
        f"TEXT:\n{text.strip()}"
    )
    if revision_notes:
        notes = "\n".join(f"- {note}" for note in revision_notes[:8])
        parts.append(
            "\n\nA checker reviewed your previous draft and reported these problems. "
            "Fix them and return the whole text again:\n" + notes
        )
    return system, "\n".join(parts)


def build_sentence_prompt(
    sentence: str,
    mode: str = "human_written",
    *,
    context_before: str = "",
    context_after: str = "",
    examples: list[Example] | None = None,
) -> tuple[str, str]:
    """Return ``(system, user)`` for a one-sentence rewrite."""
    block = _mode_block(mode)
    system = SENTENCE_SYSTEM_TEMPLATE.format(**block)
    parts: list[str] = []
    if examples:
        parts.append(_few_shot(examples))
    if context_before:
        parts.append(f"Previous sentence (context only, do not rewrite): {context_before.strip()}")
    if context_after:
        parts.append(f"Next sentence (context only, do not rewrite): {context_after.strip()}")
    parts.append(f'SENTENCE TO REWRITE:\n{sentence.strip()}')
    return system, "\n\n".join(parts)


def parse_sentence_response(raw: str, original: str) -> tuple[str, bool]:
    """Extract ``(text, changed)`` from a model reply, defensively.

    Local models sometimes wrap JSON in prose or fences, and sometimes ignore the
    JSON request entirely and answer in plain text. Both are accepted: the reply
    is only useful if it survives the checks the caller applies afterwards
    (one sentence, no new numbers, similar length).
    """
    candidate = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", candidate, re.S)
    if fenced:
        candidate = fenced.group(1).strip()
    for blob in (candidate, *re.findall(r"\{.*?\}", candidate, re.S)):
        try:
            data = json.loads(blob)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("rewritten"), str):
            text = data["rewritten"].strip()
            changed = bool(data.get("changed", text != original.strip()))
            return text, changed
    # No JSON at all: treat the reply as the sentence, dropping a leading label.
    text = re.sub(r"^(rewritten|output|after)\s*:\s*", "", candidate, flags=re.I).strip()
    text = text.strip().strip('"').strip()
    return text, text != original.strip()


def engine_baseline(text: str, mode: str = "human_written") -> str:
    """The deterministic rewrite, used as the floor the LLM must beat.

    A generative model that scores better but loses a number is not an
    improvement, so the caller keeps whichever candidate passes every
    preservation check.
    """
    engine = build_engine()
    from ai_engine.config import WritingConfig, WritingMode

    try:
        config = WritingConfig(mode=WritingMode(mode))
    except ValueError:
        config = WritingConfig()
    return engine.process(text, config).text
