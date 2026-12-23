"""Tests for the fine-tuned transformer detector and its ensemble.

The transformer is an optional signal: these tests prove it degrades cleanly
when no checkpoint or stack is present, and that the ensemble blends the
measured transformer score with the heuristic base exactly as advertised.
"""

from detection_engine import compact_transformer, transformer_detector
from detection_engine import service as service_module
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


def test_model_present_detects_checkpoint(tmp_path):
    assert transformer_detector.model_present(tmp_path) is False
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert transformer_detector.model_present(tmp_path) is True


def test_status_reports_readiness_without_loading(tmp_path, monkeypatch):
    monkeypatch.delenv("HUMANISEAI_TRANSFORMER_MODEL", raising=False)
    status = transformer_detector.status(tmp_path)
    assert {"available", "model", "trained", "model_dir", "note"} <= set(status)
    assert status["trained"] is False
    assert status["bundled"] is True  # no local checkpoint and no override
    assert status["model"] == compact_transformer.MODEL_ID


def test_default_model_dir_honours_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HUMANISEAI_TRANSFORMER_MODEL_DIR", str(tmp_path))
    assert transformer_detector.default_model_dir() == tmp_path


def test_score_text_uses_the_built_in_model_without_a_checkpoint(tmp_path, monkeypatch):
    monkeypatch.delenv("HUMANISEAI_TRANSFORMER_MODEL", raising=False)
    result = transformer_detector.score_text(AI_TEXT, tmp_path)
    assert result["model"] == compact_transformer.MODEL_ID
    assert 0 <= result["score"] <= 100


def test_service_ensembles_transformer_signal(monkeypatch):
    monkeypatch.setattr(
        service_module,
        "transformer_score",
        lambda text, *args, **kwargs: {
            "available": True,
            "model": "test-checkpoint",
            "score": 100.0,
            "label": "likely AI-generated",
        },
    )
    service = DetectionService(trained=False, use_transformer=True)
    report = service.analyse(AI_TEXT)
    block = report["transformer"]
    base = block["base_score"]
    expected = round(
        service_module.ENSEMBLE_TRANSFORMER_WEIGHT * 100.0
        + (1.0 - service_module.ENSEMBLE_TRANSFORMER_WEIGHT) * base,
        2,
    )
    assert block["ensemble"] is True
    assert block["weight"] == service_module.ENSEMBLE_TRANSFORMER_WEIGHT
    assert abs(report["score"] - expected) < 0.5
    assert report["model"]["version"] == service_module.ENSEMBLE_VERSION
    assert report["model"]["base_version"] == service_module.HEURISTIC_VERSION


def test_service_disables_transformer_when_asked(monkeypatch):
    monkeypatch.setattr(
        service_module,
        "transformer_score",
        lambda text, *args, **kwargs: {"available": True, "model": "test-checkpoint", "score": 100.0},
    )
    service = DetectionService(trained=False, use_transformer=False)
    report = service.analyse(AI_TEXT)
    assert report["transformer"]["ensemble"] is False
    assert report["transformer"]["weight"] == 0.0
    assert report["score"] == report["transformer"]["base_score"]
