"""Detector-aware humanisation: rewrite until the local detector reads text as human.

The loop is bounded, deterministic and evidence-based:

  1. rewrite with the writing engine (human_written mode by default),
  2. score with the detection engine,
  3. if the AI probability is still above target, rewrite again with a stronger
     profile (new seed, higher rewrite intensity, simpler register, shorter
     sentences, more contractions),
  4. keep the best candidate that still passes the quality gate (citations,
     numbers and entities preserved; no catastrophic length change) and, when
     installed, the semantic-similarity meaning guard,
  5. stop when the target AI probability is reached, the text stops changing,
     or the attempt budget runs out.

Nothing here guarantees any third-party detector will agree: this optimises
against this project's own local detector, which is the honest, verifiable
target. Facts, numbers, citations and quotes are never altered by the engine.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_engine.config import RewriteLevel, WritingConfig, WritingMode
from ai_engine.engine import WritingEngine
from ai_engine.quality import quality_check
from ai_engine.similarity import semantic_similarity, similarity_available
from ai_engine.transforms import PhraseSubstitution
from detection_engine.service import DetectionService

# Thresholds kept conservative on purpose: a rewrite that destroys the meaning
# to chase a lower score is not humanisation, so such candidates are rejected.
MEANING_GUARD_MIN = 65.0  # semantic similarity floor (0-100), when the extra is installed
QUALITY_FAIL_RATIO = 0.55  # output must stay within [45%, 220%] of input length


@dataclass
class HumanizedAttempt:
    attempt: int
    mode: str
    rewrite_level: str
    seed: int
    text: str
    ai_probability: float
    quality_status: str
    similarity: float | None
    changes: list[dict] = field(default_factory=list)
    note: str = ""


@dataclass
class HumanizeResult:
    original: str
    text: str
    ai_probability_before: float
    ai_probability_after: float
    target_ai_probability: float
    attempts: list[HumanizedAttempt] = field(default_factory=list)
    stop_reason: str = ""
    quality: dict[str, Any] = field(default_factory=dict)
    changes: list[dict] = field(default_factory=list)
    used_learned_lexicon: int = 0


class LearnedLexicon:
    """Substitutions learned from accepted (AI input, human output) pairs.

    Pairs are aligned with difflib; consistent source -> target replacements
    (seen in at least two pairs) are persisted to
    ``storage_dir / "learned_lexicon.json`` and merged into later rewrites, so
    the humanizer improves from its own accepted outputs without touching the
    bundled resources. All learning is local and offline.
    """

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.path = storage_dir / "learned_lexicon.json"
        self.substitutions: dict[str, str] = {}
        self.counts: dict[str, int] = {}
        self.pairs_seen = 0
        self.load()

    # -- persistence -------------------------------------------------------
    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.substitutions = {
            str(k): str(v) for k, v in (payload.get("substitutions") or {}).items()
        }
        self.counts = {
            str(k): int(v) for k, v in (payload.get("counts") or {}).items()
        }
        self.pairs_seen = int(payload.get("pairs_seen", 0))

    def save(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "substitutions": self.substitutions,
                    "counts": self.counts,
                    "pairs_seen": self.pairs_seen,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # -- learning ----------------------------------------------------------
    def observe(self, pairs: list[tuple[str, str]]) -> dict[str, int]:
        """Extract consistent substitutions from accepted (input, output) pairs.

        Only replacements that recur identically across pairs are kept, so a
        one-off edit never pollutes the lexicon. Returns per-source counts of
        newly consistent substitutions.
        """
        import difflib

        new_consistent: dict[str, int] = {}
        for source, target in pairs:
            source = source.strip()
            target = target.strip()
            if not source or not target or source == target:
                continue
            self.pairs_seen += 1
            matcher = difflib.SequenceMatcher(None, source, target, autojunk=False)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "equal":
                    continue
                src_chunk = source[i1:i2].strip()
                tgt_chunk = target[j1:j2].strip()
                if not src_chunk or not tgt_chunk:
                    continue
                # Never learn substitutions that touch citations, numbers or
                # proper-noun-like chunks (capitalised multi-word names).
                if any(ch.isdigit() for ch in src_chunk):
                    continue
                if src_chunk[0:1].isupper() and " " in src_chunk:
                    continue
                if len(src_chunk.split()) > 6 or len(tgt_chunk.split()) > 6:
                    continue
                key = src_chunk.lower()
                self.counts[key] = self.counts.get(key, 0) + 1
                if (
                    self.counts[key] >= 2
                    and key not in self.substitutions
                    and tgt_chunk.lower() != key
                ):
                    self.substitutions[key] = tgt_chunk
                    new_consistent[key] = self.counts[key]
        self.save()
        return new_consistent

    def summary(self) -> dict[str, Any]:
        ranked = sorted(
            self.substitutions.items(),
            key=lambda item: self.counts.get(item[0], 0),
            reverse=True,
        )
        return {
            "pairs_seen": self.pairs_seen,
            "substitutions": len(self.substitutions),
            "top": [
                {"source": source, "target": target, "count": self.counts.get(source, 0)}
                for source, target in ranked[:25]
            ],
        }


class HumanizerLoop:
    """Rewrite text until the detector reads it as human, within a budget."""

    def __init__(
        self,
        engine: WritingEngine,
        detector: DetectionService,
        learned: LearnedLexicon | None = None,
    ) -> None:
        self.engine = engine
        self.detector = detector
        self.learned = learned or LearnedLexicon(Path("storage"))

    # -- rewriting ---------------------------------------------------------
    def _attempt_config(self, base: WritingConfig, attempt: int) -> WritingConfig:
        """Escalate the rewrite profile with every failed attempt.

        Attempt 0 uses the requested profile. Later attempts raise the rewrite
        intensity, switch to simpler/shorter profiles and rotate the seed so
        each attempt is a genuine alternative, not a no-op.
        """
        config = WritingConfig(
            mode=base.mode,
            language=base.language,
            preserve_meaning=base.preserve_meaning,
            preserve_citations=base.preserve_citations,
            preserve_structure=base.preserve_structure,
            preserve_technical_terms=base.preserve_technical_terms,
            seed=base.seed + attempt + 1,
            rewrite_level=RewriteLevel.MAX,
        )
        if attempt % 3 == 1:
            config.mode = WritingMode.SIMPLE
        elif attempt % 3 == 2:
            config.mode = WritingMode.PARAPHRASE
        return config

    def _rewrite(self, text: str, config: WritingConfig, attempt: int) -> str:
        result = self.engine.process(text, config)
        output = result.text
        if self.learned.substitutions:
            # A final deterministic pass applies substitutions learned from
            # accepted pairs; every swap is meaning-preserving by construction.
            rng = random.Random(f"learned:{config.seed}:{attempt}")
            substituted = PhraseSubstitution(
                "learned_lexicon",
                {k: v for k, v in self.learned.substitutions.items()},
                rate=1.0,
                unique_targets=True,
            ).apply(output, rng)
            output = substituted.text
        return output

    def _passes_gate(
        self,
        source: str,
        candidate: str,
        quality: dict[str, Any],
        similarity: float | None,
    ) -> tuple[bool, str]:
        if quality.get("summary", {}).get("status") == "fail":
            return False, "quality_check_failed"
        word_ratio = (
            len(candidate.split()) / max(1, len(source.split()))
            if source.split()
            else 1.0
        )
        if not QUALITY_FAIL_RATIO <= word_ratio <= 1 / QUALITY_FAIL_RATIO:
            return False, "length_gate_failed"
        if similarity is not None and similarity < MEANING_GUARD_MIN:
            return False, "meaning_guard_failed"
        return True, "ok"

    def humanize_until_human(
        self,
        text: str,
        config: WritingConfig | None = None,
        target_ai_probability: float = 25.0,
        max_attempts: int = 6,
    ) -> HumanizeResult:
        config = config or WritingConfig(mode=WritingMode.HUMAN_WRITTEN)
        # Default to the human_written profile, but honour an explicitly
        # requested mode so academic text can be humanised while keeping its
        # register (the escalation in _attempt_config still simplifies on retry).
        max_attempts = max(1, min(10, max_attempts))

        before = round(float(self.detector.score(text)), 2)

        trail: list[HumanizedAttempt] = []
        best: HumanizeResult | None = None
        current = text
        stop_reason = "attempt_budget_exhausted"

        for attempt in range(max_attempts):
            attempt_config = self._attempt_config(config, attempt)
            candidate = self._rewrite(current, attempt_config, attempt)
            if candidate == current:
                stop_reason = "no_change"
                break

            ai_probability = round(float(self.detector.score(candidate)), 2)
            quality = quality_check(text, candidate)
            similarity_report = (
                semantic_similarity(text, candidate) if similarity_available() else None
            )
            similarity = (
                round(similarity_report["score"], 1)
                if similarity_report and similarity_report.get("score") is not None
                else None
            )
            passes, gate_reason = self._passes_gate(text, candidate, quality, similarity)

            entry = HumanizedAttempt(
                attempt=attempt + 1,
                mode=attempt_config.mode.value,
                rewrite_level=attempt_config.rewrite_level.value,
                seed=attempt_config.seed,
                text=candidate,
                ai_probability=ai_probability,
                quality_status=quality.get("summary", {}).get("status", "unknown"),
                similarity=similarity,
                changes=self._summarise_changes(text, candidate),
                note="" if passes else f"rejected: {gate_reason}",
            )

            if passes:
                current = candidate
                trail.append(entry)
                if best is None or ai_probability < best.ai_probability_after:
                    best = HumanizeResult(
                        original=text,
                        text=candidate,
                        ai_probability_before=before,
                        ai_probability_after=ai_probability,
                        target_ai_probability=target_ai_probability,
                        attempts=list(trail),
                        stop_reason="",
                        quality=quality,
                        changes=self._summarise_changes(text, candidate),
                        used_learned_lexicon=len(self.learned.substitutions),
                    )
                if ai_probability <= target_ai_probability:
                    stop_reason = "target_reached"
                    break
                continue

            # Candidate failed the gate: record it, but do not adopt it; keep
            # trying with a stronger profile on the next attempt.
            if best is None:
                best = HumanizeResult(
                    original=text,
                    text=current,
                    ai_probability_before=before,
                    ai_probability_after=ai_probability,
                    target_ai_probability=target_ai_probability,
                    attempts=[entry],
                    stop_reason="",
                    quality=quality,
                    changes=[],
                    used_learned_lexicon=0,
                )

        if best is None:
            # Every attempt was rejected: return the input unchanged, honestly.
            best = HumanizeResult(
                original=text,
                text=text,
                ai_probability_before=before,
                ai_probability_after=before,
                target_ai_probability=target_ai_probability,
                attempts=[],
                stop_reason="all_attempts_rejected",
                quality=quality_check(text, text),
                changes=[],
                used_learned_lexicon=0,
            )

        best.stop_reason = stop_reason or best.stop_reason
        best.text = current if stop_reason == "target_reached" else best.text
        return best

    def _summarise_changes(self, source: str, candidate: str) -> list[dict]:
        import difflib

        changes: list[dict] = []
        matcher = difflib.SequenceMatcher(None, source, candidate, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            changes.append(
                {
                    "opcode": tag,
                    "source": source[i1:i2],
                    "target": candidate[j1:j2],
                }
            )
        return changes[:40]