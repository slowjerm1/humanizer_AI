from ai_engine.robustness import RAID_RATES, apply_all_attacks, apply_attack, robustness_report

TEXT = (
    "The committee was established in 1990 and comprises 25 members. "
    "It is important to note that the framework plays a crucial role in the process. "
    "Furthermore, the results demonstrate a significant improvement."
)


def test_all_attacks_available():
    assert set(RAID_RATES) == {
        "alternative_spelling",
        "article_deletion",
        "homoglyph",
        "insert_paragraphs",
        "number_swap",
        "misspelling",
        "synonym",
        "upper_lower",
        "whitespace",
        "zero_width_space",
    }


def test_zero_width_space_inserts_unicode():
    result = apply_attack("hello world", "zero_width_space", seed=1)
    assert "​" in result.text


def test_homoglyph_replaces_characters():
    result = apply_attack("example", "homoglyph", seed=1)
    assert result.text != "example"
    assert any(ord(char) > 127 for char in result.text)


def test_number_swap_changes_digits():
    result = apply_attack("There are 25 members and 100 chairs.", "number_swap", seed=3)
    assert result.text != "There are 25 members and 100 chairs."


def test_article_deletion_rate_is_deterministic():
    text = "the cat and a dog and an owl and the bird"
    first = apply_attack(text, "article_deletion", seed=5)
    second = apply_attack(text, "article_deletion", seed=5)
    assert first.text == second.text
    assert first.text != text
    assert len(first.text) < len(text)


def test_alternative_spelling_british():
    result = apply_attack("The color of the organization.", "alternative_spelling", seed=1)
    assert "colour" in result.text
    assert "organisation" in result.text


def test_apply_all_attacks():
    results = apply_all_attacks(TEXT)
    assert set(results) == set(RAID_RATES)


def test_robustness_report_structure():
    report = robustness_report(TEXT, lambda value: 80.0 if "important" in value else 20.0)
    assert report["baseline_score"] == 80.0
    assert len(report["attacks"]) == len(RAID_RATES)
    assert "mean_score_drop" in report