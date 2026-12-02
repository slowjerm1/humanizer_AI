"""Word-class safety, grammar repair, phrase bank, synonyms and tone presets."""

from __future__ import annotations

import pytest

from ai_engine.config import WritingConfig
from ai_engine.engine import build_engine
from ai_engine.grammar import correct_grammar, grammar_report
from ai_engine.lexicon import load_lexicon
from ai_engine.transforms import preserve_inflection
from ai_engine.wordclass import class_of, compatible
from ai_engine.words import MEANING_CRITICAL, is_known_word

AI_TEXT = (
    "It is important to note that organizations that utilize AI technologies can significantly "
    "enhance operational efficiency. Furthermore, AI systems have the ability to analyze copious "
    "amounts of data in order to facilitate informed decision making."
)


@pytest.fixture()
def offline_engine():
    return build_engine(load_lexicon(use_asset=False))


# --- word classes -----------------------------------------------------------
def test_verb_is_never_replaced_by_an_adjective():
    assert class_of("enhance") == "verb"
    assert class_of("better") == "adjective"
    assert not compatible("enhance", "better")


def test_rank_adjectives_stay_swappable():
    assert compatible("numerous", "many")
    assert compatible("significant", "key")


def test_adverbs_may_become_function_words():
    assert compatible("approximately", "about")
    assert not compatible("appeared", "was")


def test_plural_noun_keeps_its_number():
    assert compatible("industries", "businesses")


def test_learned_lexicon_drops_wrong_class_pairs():
    lexicon = load_lexicon()
    assert lexicon.candidates("enhance") == {}
    assert lexicon.candidates("including") == {}


def test_inflection_never_invents_a_word():
    assert preserve_inflection("reported", "said") == "said"
    assert preserve_inflection("reported", "say") == "said"
    assert preserve_inflection("denied", "refused") == "refused"
    assert is_known_word("said")
    assert not is_known_word("saided")
    assert not is_known_word("liking")


# --- grammar ----------------------------------------------------------------
def test_grammar_reports_and_repairs_the_seed_sentence():
    text = (
        "A important issue is that the the report were delayed. Their is alot of informations in "
        "the appendix, and it dont include the figures. These strategy has a practise that "
        "effects the outcome."
    )
    report = grammar_report(text)
    assert report["issue_count"] >= 8
    corrected, applied = correct_grammar(text)
    assert corrected.startswith("An important issue")
    assert "the report were delayed" in corrected
    assert "a lot of information" in corrected
    assert "it doesn't include" in corrected
    assert "This strategy has a practice that affects" in corrected
    assert len(applied) >= 8
    assert grammar_report(corrected)["issue_count"] < report["issue_count"]


def test_grammar_leaves_real_nouns_alone():
    assert correct_grammar("It produces effects on health.[0]".replace("[0]", ""))[0] == (
        "It produces effects on health."
    )
    # "practise" after "will" is the verb: it must stay, not become "practice".
    assert correct_grammar("We will practise tomorrow.")[0] == "We will practise tomorrow."


def test_grammar_endpoint_counts(client):
    body = client.post("/api/v1/grammar/fix", json={"text": "A issue were found."}).json()
    assert body["after"]["issue_count"] <= body["before"]["issue_count"]
    assert body["applied"]


def test_pipeline_repairs_grammar_by_default(offline_engine):
    result = offline_engine.process("A important issue is that the the report failed.")
    assert result.text.startswith("An important issue")
    assert "the the" not in result.text


def test_grammar_repair_can_be_disabled(offline_engine):
    # Article agreement is its own long-standing transform; this switch only
    # controls the wider grammar pass, so pick a defect it owns.
    result = offline_engine.process(
        "The report were delayed and it dont work.", WritingConfig(repair_grammar=False)
    )
    assert "it dont work" in result.text


# --- phrase bank ------------------------------------------------------------
def test_phrase_bank_clears_formulaic_openers(offline_engine):
    result = offline_engine.process(AI_TEXT, WritingConfig(mode="human_written"))
    lowered = result.text.lower()
    assert "it is important to note" not in lowered
    assert "have the ability to" not in lowered
    assert "in order to" not in lowered
    assert "utilize" not in lowered


def test_protected_markers_survive_in_academic(offline_engine):
    text = "Furthermore, the results were consistent. In conclusion, the effect was small."
    result = offline_engine.process(text, WritingConfig(mode="academic"))
    assert "Furthermore," in result.text
    assert "In conclusion," in result.text


def test_academic_and_formal_stay_distinguishable(offline_engine):
    academic = offline_engine.process(AI_TEXT, WritingConfig(mode="academic")).text
    formal = offline_engine.process(AI_TEXT, WritingConfig(mode="formal")).text
    assert academic != formal


# --- synonyms ---------------------------------------------------------------
def test_synonyms_are_same_class(client):
    body = client.post("/api/v1/synonyms", json={"word": "important"}).json()
    assert body["class"] == "adjective"
    assert body["alternatives"]


def test_synonyms_refuse_function_words(client):
    body = client.post("/api/v1/synonyms", json={"word": "because"}).json()
    assert body["alternatives"] == []
    assert "Function words" in body["reason"]


def test_synonyms_refuse_to_change_claim_strength(client):
    body = client.post("/api/v1/synonyms", json={"word": "may"}).json()
    assert body["alternatives"] == []


def test_synonym_annotation_has_offsets(client):
    body = client.post("/api/v1/synonyms", json={"text": "This important result shows a big change."}).json()
    assert body["replaceable"] >= 1
    for item in body["words"]:
        assert item["start"] < item["end"]
        assert item["alternatives"]


# --- tone presets -----------------------------------------------------------
def test_tone_presets_are_listed(client):
    presets = client.get("/api/v1/tones").json()["presets"]
    keys = {preset["key"] for preset in presets}
    assert {"academic", "formal", "simple", "casual", "natural", "concise"} <= keys


def test_retone_keeps_its_voice_and_repairs_grammar(client):
    text = (
        "It is important to note that organizations utilize AI. In conclusion, a practise "
        "was adopted and it dont work."
    )
    body = client.post(
        "/api/v1/retone", json={"text": text, "preset": "academic", "max_attempts": 2}
    ).json()
    assert body["preset"]["key"] == "academic"
    assert {attempt["mode"] for attempt in body["attempts"]} == {"academic"}
    assert body["grammar"]["after"] <= body["grammar"]["before"]


def test_retone_rejects_unknown_preset(client):
    response = client.post("/api/v1/retone", json={"text": "Hello there.", "preset": "shakespeare"})
    assert response.status_code == 422


def test_retone_is_deterministic(client):
    first = client.post("/api/v1/retone", json={"text": AI_TEXT, "preset": "simple"}).json()
    second = client.post("/api/v1/retone", json={"text": AI_TEXT, "preset": "simple"}).json()
    assert first["final"]["text"] == second["final"]["text"]


def test_meaning_critical_words_are_declared():
    assert {"significant", "may", "not"} <= MEANING_CRITICAL


# --- training data ----------------------------------------------------------
def test_dataset_builder_refuses_ai_only_data(tmp_path):
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "training/scripts/build_detection_dataset.py",
            "--output",
            str(tmp_path / "x.csv"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "No human text" in result.stderr


def test_dataset_builder_labels_both_classes(tmp_path):
    import csv
    import subprocess
    import sys

    output = tmp_path / "labelled.csv"
    result = subprocess.run(
        [
            sys.executable,
            "training/scripts/build_detection_dataset.py",
            "--asset-dir",
            "data/raw/asset",
            "--asset-limit",
            "200",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    rows = list(csv.DictReader(output.open()))
    labels = {row["label"] for row in rows}
    splits = {row["split"] for row in rows}
    assert labels == {"ai", "human"}
    assert splits == {"train", "test"}
    # The unrewritten AI prompts are part of the AI class: without them the model
    # only ever sees this project's own rewrites as "AI".
    assert any("Artificial intelligence" in row["text"] for row in rows if row["label"] == "ai")
