from ai_engine.textutils import (
    count_syllables,
    preserve_case,
    sentence_spans,
    split_sentences,
    word_spans,
)


def test_sentence_spans_handles_abbreviations_and_decimals():
    text = "Dr. Smith paid 3.14 dollars. He left! Did he? Yes."
    sentences = split_sentences(text)
    assert sentences == [
        "Dr. Smith paid 3.14 dollars.",
        "He left!",
        "Did he?",
        "Yes.",
    ]


def test_sentence_spans_preserve_offsets():
    text = "  First sentence.  Second sentence!"
    spans = sentence_spans(text)
    assert [span.text for span in spans] == ["First sentence.", "Second sentence!"]
    for span in spans:
        assert text[span.start:span.end] == span.text


def test_word_spans_include_contractions():
    assert [span.text for span in word_spans("Don't stop believing")] == [
        "Don't",
        "stop",
        "believing",
    ]


def test_preserve_case():
    assert preserve_case("Hello", "world") == "World"
    assert preserve_case("HELLO", "world") == "WORLD"
    assert preserve_case("hello", "World") == "World"


def test_count_syllables():
    assert count_syllables("cat") == 1
    assert count_syllables("table") == 2
    assert count_syllables("beautiful") >= 3