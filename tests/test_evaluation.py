from ai_engine.config import WritingMode
from ai_engine.engine import build_engine
from ai_engine.evaluation import evaluate_modes, text_metrics
from ai_engine.lexicon import load_lexicon


def test_text_metrics_capture_style():
    text = (
        "It is important to note that the framework plays a crucial role. "
        "Furthermore, the results demonstrate a comprehensive approach."
    )
    metrics = text_metrics(text)
    assert metrics["sentence_count"] == 2
    assert metrics["ai_phrase_density"] > 0
    assert metrics["word_count"] > 10


def test_evaluate_modes_compares_without_detector_scores():
    engine = build_engine(load_lexicon(use_asset=False))
    result = evaluate_modes(
        engine,
        "Furthermore, it is important to note that we utilize this method.",
        [WritingMode.HUMAN_WRITTEN, WritingMode.ACADEMIC],
    )
    assert len(result["modes"]) == 2
    assert result["modes"][0]["mode"] == "human_written"
    assert "Detector scores are intentionally excluded" in result["note"]
    assert all("flesch_reading_ease" in mode["metrics"] for mode in result["modes"])
