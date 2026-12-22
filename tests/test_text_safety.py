"""The rewriter must never damage a writer's words or reverse their meaning."""

from __future__ import annotations

import pytest

from ai_engine import resources
from ai_engine.config import LanguageConvention, WritingConfig, WritingMode
from ai_engine.engine import build_engine
from ai_engine.lexicon import load_lexicon
from ai_engine.paraphrasing import find_offers
from ai_engine.proofreader import find_issues

TEXTS = [
    "Developing economies are represented equally in the report, and many liked the plan that came with it.",
    "The use of technology leads to better results in our daily work, but the need to rest is real.",
    "We have to act because the health of the public went down. Although costs rose, the policy worked.",
    "It should be noted that the filter in the program is biased. She will not agree, and it is what it is.",
]


@pytest.fixture(scope="module")
def writer():
    return build_engine(load_lexicon(use_asset=False))


def rewrite(writer, text, mode, rate=1.0, **options):
    options.setdefault("rewrite_level", "max")
    return writer.process(text, WritingConfig(mode=mode, extra={"paraphrase_rate": rate}, **options)).text


@pytest.mark.parametrize("mode", list(WritingMode))
@pytest.mark.parametrize("text", TEXTS)
def test_no_mode_adds_a_mistake(writer, text, mode):
    before = {(issue.rule_id, issue.text.lower()) for issue in find_issues(text, style=False)}
    for seed in range(4):
        output = rewrite(writer, text, mode, seed=seed)
        added = [issue for issue in find_issues(output, style=False)
                 if (issue.rule_id, issue.text.lower()) not in before]
        assert not added, (output, added)


@pytest.mark.parametrize("mode", list(WritingMode))
def test_known_garbling_does_not_return(writer, mode):
    for text in TEXTS:
        output = rewrite(writer, text, mode).lower()
        for broken in ("developeding", " sented", "likking", "cammed", "stronger leads", "better leads",
                       "'ve to", "'ll not", "the have to", "biassed", "philtre"):
            assert broken not in output, output


@pytest.mark.parametrize("mode", [WritingMode.SHORTEN, WritingMode.PARAPHRASE, WritingMode.HUMAN_WRITTEN])
def test_cause_and_concession_keep_their_direction(writer, mode):
    for seed in range(8):
        output = rewrite(writer, "Farmers sold their land because the harvest had failed badly that year.", mode, seed=seed)
        cause = output.lower().replace("since", "because").replace("as the harvest", "because the harvest")
        if "because" in cause:
            assert cause.index("harvest") > cause.index("because"), output
            assert not cause.startswith("because farmers"), output


def test_a_split_never_leaves_a_fragment(writer):
    fragments = {
        "These flies are clothed in black or very pale golden hairs that catch the light, and are themselves either black or metallic green.": ". Are",
        "He is released back into the wild with more adult feathers than before, and a tracking device strapped to his back, and leads them home.": ". A tracking",
    }
    for text, fragment in fragments.items():
        for mode in WritingMode:
            assert fragment not in rewrite(writer, text, mode), mode
    kept = "The town grew quickly after the railway arrived from the coast, and the new harbour was finished in the following year."
    assert any("coast. The new harbour" in rewrite(writer, kept, mode) for mode in WritingMode)


def test_frozen_words_survive_every_mode(writer):
    text = "We need to improve the main goal, and many people often use it."
    for mode in WritingMode:
        config = WritingConfig(mode=mode, rewrite_level="max",
                               extra={"paraphrase_rate": 1.0, "frozen_terms": ["need to", "main goal", "often"]})
        output = writer.process(text, config).text.lower()
        assert all(term in output for term in ("need to", "main goal", "often")), output


def test_paraphrases_depend_on_context():
    def offered(text: str) -> set[str]:
        return {text[offer.start:offer.end].lower() for offer in find_offers(text)}

    assert "need to" in offered("We need to act.")
    assert "need to" not in offered("There is a need to act.")
    assert "results in" in offered("This often results in delays.")
    assert "results in" not in offered("They achieve better results in our work.")
    assert "many" in offered("Many students agree.")
    assert "many" not in offered("How many students agree?")
    assert "often" not in offered("It happens more often now.")


def test_plain_text_is_actually_reworded(writer):
    text = ("We need to improve our current workflow to help the team work faster and reduce common problems. "
            "A good solution will provide clear benefits and allow everyone to understand the main goal.")
    output = rewrite(writer, text, WritingMode.PARAPHRASE)
    assert output != text
    assert "everyone" in output or "everybody" in output


@pytest.mark.parametrize("language", list(LanguageConvention))
def test_spelling_conversion_leaves_ordinary_words_alone(writer, language):
    text = "The filter is biased, so in practice we draft analyses by gauge, on buses, with an ankle check and a reflection."
    config = WritingConfig(mode=WritingMode.JOURNAL, language=language, rewrite_level="quality")
    assert writer.process(text, config).text == text


def test_spelling_conversion_still_works(writer):
    def convert(text, language):
        return writer.process(text, WritingConfig(mode=WritingMode.JOURNAL, language=language)).text

    assert convert("The color of the center was organized.", "british_english") == "The colour of the centre was organised."
    assert convert("The colour of the programme centre.", "american_english") == "The color of the program center."


def test_british_table_uses_current_spellings():
    table = resources.us_to_gb_spelling()
    for word in ("ankle", "bevy", "biased", "filter", "gram", "lathe", "practice", "reflection", "yogurt"):
        assert word not in table
    assert not [value for value in table.values() if "ouriz" in value]
