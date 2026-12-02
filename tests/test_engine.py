from ai_engine.config import Tone, WritingConfig, WritingLevel, WritingMode


def test_ai_ism_replacement(engine):
    config = WritingConfig(mode=WritingMode.HUMAN_WRITTEN, language="american_english")
    result = engine.process(
        "Furthermore, it is important to note that we utilize this method.", config
    )
    assert "Furthermore" not in result.text
    assert "utilize" not in result.text
    assert "also" in result.text.lower()
    assert "use" in result.text.lower()


def test_preserves_citations_numbers_and_acronyms(engine):
    text = (
        "The WERS framework (Davis et al., 2024) improves accuracy by 12.5% "
        "for GPT-4 users. Furthermore, it is important to note that this matters."
    )
    result = engine.process(text, WritingConfig(language="american_english"))
    assert "(Davis et al., 2024)" in result.text
    assert "12.5%" in result.text
    assert "WERS" in result.text
    assert "GPT-4" in result.text


def test_preserves_structure(engine):
    text = "# Heading\n\nFurthermore, this is a test sentence.\n\n- A list item"
    result = engine.process(text, WritingConfig())
    assert result.text.startswith("# Heading")
    assert "- A list item" in result.text


def test_deterministic_with_seed(engine):
    text = "The committee was established in 1990 and comprises numerous members. Furthermore, it is important to note that the region was developed."
    first = engine.process(text, WritingConfig(seed=7))
    second = engine.process(text, WritingConfig(seed=7))
    assert first.text == second.text


def test_custom_instructions_disable_contractions(engine):
    text = "It is important to note that we do not utilize this method. It is simple."
    config = WritingConfig(
        mode=WritingMode.INFORMAL,
        custom_style=True,
        custom_instructions="no contractions",
        language="american_english",
    )
    result = engine.process(text, config)
    assert "don't" not in result.text
    assert "It's" not in result.text


def test_tone_override_uses_profile(engine):
    config = WritingConfig(mode=WritingMode.HUMAN_WRITTEN, tone=Tone.ACADEMIC)
    assert config.effective_rates()["contraction"] == 0.0


def test_writing_level_changes_rates():
    easy = WritingConfig(writing_level=WritingLevel.EASY).effective_rates()
    hard = WritingConfig(writing_level=WritingLevel.VERY_DIFFICULT).effective_rates()
    assert easy["lexical"] > hard["lexical"]
    assert easy["sentence_split"] > hard["sentence_split"]


def test_empty_input_warns(engine):
    result = engine.process("   ", WritingConfig())
    assert result.warnings


def test_paraphrase_mode_changes_text(engine):
    text = "The committee was established in 1990 and comprises numerous members. The region was developed rapidly."
    result = engine.process(text, WritingConfig(mode=WritingMode.PARAPHRASE, language="american_english"))
    assert result.text != text