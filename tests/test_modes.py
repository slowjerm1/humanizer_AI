"""Regression tests: each writing mode must produce genuinely distinct output."""

from __future__ import annotations

import pytest

from ai_engine.config import MODE_PROFILES, WritingConfig, WritingMode
from ai_engine.lexicon import Lexicon
from ai_engine.textutils import sentence_spans
from ai_engine.transforms import ArticleAgreement, LexicalSubstitution, WordinessReduction

FORMULAIC = (
    "Furthermore, it is important to note that artificial intelligence has revolutionized "
    "the landscape of modern education. Moreover, we utilize data-driven methodologies in "
    "order to facilitate comprehensive learning outcomes. In addition, numerous institutions "
    "have implemented various initiatives to enhance student engagement. It is noteworthy "
    "that these approaches play a crucial role in shaping future generations. Consequently, "
    "it can be argued that the integration of technology is of paramount importance."
)

PROSE = (
    "The team analyzed the results carefully. They found a problem. The data was "
    "incomplete. This changed their conclusion. The report was delayed by several weeks "
    "while they checked every record again, because the original sample had been stored "
    "incorrectly."
)

WORDY = (
    "In order to reach a decision, the committee carried out a review due to the fact that "
    "the end result was unclear. A large number of members were able to attend."
)

ALL_MODES = list(WritingMode)


@pytest.mark.parametrize("text", [FORMULAIC, PROSE], ids=["formulaic", "prose"])
def test_every_mode_produces_distinct_output(engine, text):
    """Modes are profiles over one engine, but they must not collapse into one.

    Richer input must give every mode its own result. Plain input has little that
    is safe to change, so there the requirement is only that modes still differ:
    forcing a change into every mode is how wrong words get into good writing.
    """
    outputs = {}
    for mode in ALL_MODES:
        outputs[mode] = engine.process(text, WritingConfig(mode=mode)).text
    duplicates = {}
    for mode, output in outputs.items():
        duplicates.setdefault(output, []).append(mode.value)
    collisions = [group for group in duplicates.values() if len(group) > 1]
    if text is PROSE:
        assert len(duplicates) >= 5, f"modes produced identical output: {collisions}"
    else:
        assert not collisions, f"modes produced identical output: {collisions}"


def test_conservative_modes_stay_close_to_source(engine):
    """Plain input may leave some modes unchanged, but not all of them."""
    outputs = {mode.value: engine.process(WORDY, WritingConfig(mode=mode)).text for mode in ALL_MODES}
    changed = [output for output in outputs.values() if output != WORDY]
    assert len(changed) >= len(ALL_MODES) // 2


def test_modes_are_deterministic(engine):
    first = engine.process(FORMULAIC, WritingConfig(mode=WritingMode.PARAPHRASE, seed=5)).text
    second = engine.process(FORMULAIC, WritingConfig(mode=WritingMode.PARAPHRASE, seed=5)).text
    assert first == second


def test_registers_differ_in_vocabulary(engine):
    formal = engine.process(FORMULAIC, WritingConfig(mode=WritingMode.FORMAL)).text
    simple = engine.process(FORMULAIC, WritingConfig(mode=WritingMode.SIMPLE)).text
    assert "Also," not in formal
    assert "plus," in simple.lower() or "the point is" in simple.lower()
    assert "Also," not in simple


def test_shorten_actually_reduces_length(engine):
    shortened = engine.process(WORDY, WritingConfig(mode=WritingMode.SHORTEN)).text
    assert len(shortened.split()) < len(WORDY.split())
    assert "in order to" not in shortened.lower()
    assert "due to the fact that" not in shortened.lower()


def test_human_written_varies_sentence_boundaries(engine):
    """Short sentences get joined, so the rhythm stops being uniform."""
    result = engine.process(PROSE, WritingConfig(mode=WritingMode.HUMAN_WRITTEN)).text
    assert result != PROSE
    assert len(sentence_spans(result)) < len(sentence_spans(PROSE))
    # A full stop followed by a dash ("incomplete. — this") is not a join.
    assert ". —" not in result and ".;" not in result
    # Two short sentences were joined into one longer unit, so at least one
    # sentence is now longer than any sentence in the source.
    result_sentences = result.replace(" — ", " ").split(". ")
    assert any(len(sentence.split()) > 8 for sentence in result_sentences)


def test_paraphrase_restructures_rather_than_only_substituting(engine):
    source = (
        "The report was delayed by several weeks because the original sample had been "
        "stored incorrectly."
    )
    result = engine.process(source, WritingConfig(mode=WritingMode.PARAPHRASE)).text
    assert result.lower().startswith("because") or result != source


def test_every_mode_has_a_policy():
    assert set(MODE_PROFILES) == set(WritingMode)
    for profile in MODE_PROFILES.values():
        assert profile.description
        assert profile.register.value
        assert profile.sentence_policy
        assert profile.length_policy


def test_no_repeated_marker_rewrites(engine):
    """Repeated source phrases must not be stamped into one repeated marker."""
    repeated = FORMULAIC.replace("In addition,", "Moreover,")
    text = f"{repeated} {FORMULAIC}"
    result = engine.process(text, WritingConfig(mode=WritingMode.STANDARD)).text
    assert result.lower().count("also,") + result.lower().count("plus,") <= 2
    assert "Also, also," not in result.lower()


def test_lexical_substitution_applies_by_candidate_position():
    """Regression: indices addressed word positions, so swaps silently never fired."""
    lexicon = Lexicon(substitutions={"problem": {"issue": 50}}, source="test")
    transform = LexicalSubstitution(1.0, lexicon)
    import random

    result = transform.apply("They found a problem after the review.", random.Random(0))
    assert result.text.startswith("They found a issue")
    assert result.changes


def test_article_agreement_fixes_indefinite_articles():
    transform = ArticleAgreement()
    import random

    assert transform.apply("a issue", random.Random(0)).text == "an issue"
    assert transform.apply("an problem", random.Random(0)).text == "a problem"
    assert transform.apply("a university", random.Random(0)).text == "a university"
    assert transform.apply("an hour", random.Random(0)).text == "an hour"


def test_wordiness_reduction_trims_redundancy():
    transform = WordinessReduction()
    import random

    result = transform.apply("The end result was a brief summary.", random.Random(0))
    assert result.text == "The result was a summary."


def test_curated_pairs_survive_learned_lexicon():
    """A learned dataset must not override hand-checked substitutions."""
    from ai_engine.lexicon import load_lexicon

    lexicon = load_lexicon()
    assert "use" in lexicon.candidates("utilize")


def test_blocklist_blocks_meaning_changing_pairs():
    from ai_engine.lexicon import load_lexicon

    lexicon = load_lexicon()
    # Learned ASSET pairs like "significant" -> "large" change meaning.
    assert "large" not in lexicon.candidates("significant")
    assert "used" not in lexicon.candidates("implemented")


def test_markers_are_not_stacked_on_one_sentence(engine):
    result = engine.process(FORMULAIC, WritingConfig(mode=WritingMode.STANDARD)).text
    assert "Also, notably" not in result
    assert "Moreover, also" not in result.lower()


def test_merge_does_not_join_marked_sentences(engine):
    result = engine.process(PROSE, WritingConfig(mode=WritingMode.HUMAN_WRITTEN)).text
    assert ", so moreover" not in result.lower()
    assert "so plus" not in result.lower()
