import re

from detection_engine.features import extract_features
from detection_engine.heuristics import category, probabilities
from detection_engine.service import DetectionService

AI_TEXT = (
    "It is important to note that the framework plays a crucial role in the evolving "
    "landscape of data-driven decision making. Furthermore, the implementation "
    "demonstrates a comprehensive approach to leakage-safe preprocessing, class-sensitive "
    "evaluation and runtime input validation. Moreover, the results indicate that the "
    "proposed methodology is highly effective across a wide range of scenarios. In "
    "conclusion, this study underscores the significance of robust and reproducible "
    "machine learning systems."
)

HUMAN_TEXT = (
    "I missed the bus again. It was raining, and my shoes were soaked by the time I got "
    "to work. My manager laughed, then handed me a towel. We spent the morning fixing a "
    "broken report, and honestly, it felt good to finally get it done. Can we try that "
    "again tomorrow? Maybe with coffee first."
)


def test_features_capture_distributions():
    features = extract_features(AI_TEXT)
    assert features.word_count > 50
    assert features.sentence_count == 4
    assert features.avg_sentence_length > 10
    assert features.ai_phrase_count >= 4


def test_ai_text_scores_higher_than_human_text():
    service = DetectionService(trained=False)
    ai_score = service.score(AI_TEXT)
    human_score = service.score(HUMAN_TEXT)
    assert ai_score > human_score
    assert ai_score >= 45


def test_analysis_contains_uncertainty_and_sentences():
    service = DetectionService(trained=False)
    report = service.analyse(AI_TEXT)
    assert re.match(r"HAI-DX4K-\d{4}-\d{2}-\d{2}-[A-Z0-9]{4}", report["report_id"])
    assert len(report["sentences"]) == 4
    assert report["uncertainty"]["confidence"] in {"low", "medium", "high"}
    assert report["metadata"]["word_count"] > 0
    assert report["analysis"]


def test_probabilities_sum_to_100():
    values = probabilities(82)
    assert abs(sum(values.values()) - 100.0) < 0.2


def test_categories():
    assert category(80) == "Very likely AI-generated"
    assert category(55) == "AI-assisted / paraphrased"
    assert category(10) == "Likely human"