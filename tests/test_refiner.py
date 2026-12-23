"""Measured rewriting: every edit is checked against the detector before it is kept."""

from __future__ import annotations

import random

import pytest

from ai_engine.adversarial import HumanizerLoop, LearnedLexicon
from ai_engine.config import WritingConfig, WritingMode
from ai_engine.plain_wording import PLAIN
from ai_engine.proofreader import find_issues
from ai_engine.refiner import Refiner, detector_measure
from ai_engine.transforms import ArticleAgreement, Contraction, SentenceRestructure, lower_opening
from detection_engine.service import DetectionService, passage_spans

ESSAY = (
    "Climate change represents one of the most pressing challenges facing humanity today. Rising temperatures "
    "of 1.5 degrees have led to more frequent droughts, which disproportionately affect vulnerable communities (Smith, 2021). "
    "Additionally, international cooperation plays a crucial role in ensuring that commitments are met. "
    'The report says "we must leverage every tool" in its summary. '
    "In conclusion, addressing climate change requires a collective effort that transcends national boundaries."
)


@pytest.fixture(scope="module")
def detector():
    return DetectionService()


@pytest.fixture()
def refiner(engine, detector):
    return Refiner(engine, detector_measure(detector))


def _config(mode: WritingMode = WritingMode.HUMAN_WRITTEN) -> WritingConfig:
    return WritingConfig(mode=mode)


def _errors(text: str) -> int:
    return sum(issue.severity == "error" for issue in find_issues(text, style=False))


def test_edits_lower_the_score_and_keep_the_facts(refiner, detector):
    result = refiner.refine(ESSAY, _config())
    assert detector.score(ESSAY) - detector.score(result.text) > 20
    for kept in ("1.5 degrees", "(Smith, 2021)", '"we must leverage every tool"'):
        assert kept in result.text
    assert _errors(result.text) <= _errors(ESSAY)


def test_result_is_repeatable(refiner):
    assert refiner.refine(ESSAY, _config()).text == refiner.refine(ESSAY, _config()).text


def test_an_edit_that_does_not_help_is_not_made(engine):
    assert Refiner(engine, lambda text: 0.0).refine(ESSAY, _config()).text == ESSAY


def test_formal_text_stays_formal(refiner):
    text = refiner.refine(ESSAY, _config(WritingMode.ACADEMIC)).text
    assert "n't" not in text and "lots of" not in text


def test_only_limits_the_edits(refiner):
    spans = passage_spans(ESSAY)
    result = refiner.refine(ESSAY, _config(), only={2}, spans=spans)
    assert len(result.sentences) == len(spans)
    assert [i for i, span in enumerate(spans) if span.text != result.sentences[i]] == [2]


def test_time_limit_is_reported(refiner):
    result = refiner.refine(ESSAY, _config(), budget=0)
    assert result.text == ESSAY and not result.finished


def test_every_rule_offers_real_wording():
    for rule in PLAIN:
        options = (*rule.neutral, *rule.formal, *rule.simple)
        assert options and all(option.strip() == option != "" for option in options), rule.pattern.pattern


def test_loop_returns_its_best_safe_version(engine, detector, tmp_path):
    loop = HumanizerLoop(engine, detector, LearnedLexicon(tmp_path))
    result = loop.humanize_until_human(ESSAY, _config(), target_ai_probability=0.0, max_attempts=3)
    safe = [item for item in result.attempts if not item.note]
    assert result.ai_probability_after == min(item.ai_probability for item in safe)
    assert result.ai_probability_after == round(detector.score(result.text), 2)


def test_unsafe_draft_is_never_the_best(engine, detector, tmp_path):
    loop = HumanizerLoop(engine, detector, LearnedLexicon(tmp_path))
    human = "I missed the bus twice, so I walked home and got soaked."
    best, score, _ = loop.best_version(ESSAY, [human], _config())
    assert best == ESSAY and score == round(detector.score(ESSAY), 2)


def test_selected_sentences_lower_the_whole_score(client, detector):
    chosen = list(range(len(passage_spans(ESSAY))))
    data = client.post("/api/v1/rewrite/sections", json={"text": ESSAY, "sentences": chosen}).json()
    assert detector.score(ESSAY) - detector.score(data["text"]) > 10
    for item in data["sentences"]:
        assert item["rewritten"] in data["text"]


def _contracted(engine, text: str) -> str:
    return Contraction(engine.contractions, 1.0).apply(text, random.Random(0)).text


def test_only_the_helping_verb_contracts(engine):
    assert _contracted(engine, "I had a cat.") == "I had a cat."
    assert _contracted(engine, "I had never seen it.") == "I'd never seen it."


@pytest.mark.parametrize("text", ["It held a universe of stories.", "She drove a used car.", "It was an unusual day.", "He won a one-off prize."])
def test_articles_follow_the_sound(text):
    assert ArticleAgreement().apply(text, random.Random(0)).text == text


def test_sentences_that_cannot_be_turned_or_joined():
    reason = "The real reason she never called you back was because she had moved to another city."
    assert SentenceRestructure(1.0, min_words=5).apply(reason, random.Random(0)).text == reason
    assert lower_opening('"Ready?" it asked.') is None
