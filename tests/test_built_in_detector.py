"""The detector models that ship with the app, and the optional larger ones."""

from __future__ import annotations

import json
import os
import sys
import types

import pytest

from detection_engine import (
    compact_transformer,
    isolated,
    model_store,
    perplexity,
    providers,
    transformer_detector,
)
from detection_engine.built_in import load_built_in
from detection_engine.service import DetectionService
from detection_engine.word_model import load_word_model

# Written for these tests; neither text is in the training data.
AI_TEXT = (
    "Climate change represents one of the most significant challenges facing humanity today. Rising global "
    "temperatures have led to more frequent extreme weather events, disrupting ecosystems and communities "
    "worldwide. Furthermore, the impact on agriculture threatens food security, particularly in developing "
    "nations. Addressing this complex issue requires a comprehensive approach that combines technological "
    "innovation, policy reform, and international cooperation. By embracing renewable energy and fostering "
    "sustainable practices, societies can mitigate these effects and build a more resilient future for "
    "generations to come."
)
HUMAN_TEXT = (
    "I missed the bus again this morning, so I ended up walking the whole way with my bag on one shoulder and "
    "half a sandwich in my hand. My brother rang twice. He wanted to know if I still had his charger, which I "
    "did, but I told him no because he never gives mine back. By the time I got to class the door was shut and "
    "Mr Owusu just looked at me. We had a test. I think I got about six right out of ten, maybe seven if he "
    "is feeling kind about the last one."
)


def test_models_ship_with_the_app_and_separate_the_examples():
    service = DetectionService()
    assert service.built_in is not None
    assert service.score(AI_TEXT) > 70
    assert service.score(HUMAN_TEXT) < 30


def test_report_is_calibrated_and_uses_the_transformer():
    service = DetectionService()
    report = service.analyse(AI_TEXT)
    assert report["calibration"]["active"] is True
    assert report["calibration"]["metrics"]["examples"] >= 1000
    assert report["transformer"]["ensemble"] is True
    assert report["transformer"]["bundled"] is True
    assert 0 < report["transformer"]["weight"] <= 1
    assert report["benchmark"]["samples"] >= 1000
    band = report["uncertainty"]
    assert band["lower_bound"] <= report["score"] <= band["upper_bound"]
    # The rewriting tools use score(); it must be the number the report shows.
    assert report["score"] == service.score(AI_TEXT)
    assert sum(report["probabilities"].values()) == pytest.approx(100, abs=0.2)


def test_benchmark_figures_agree_with_their_counts():
    benchmark = load_built_in().benchmark
    counts = benchmark["confusion_matrix"]
    assert sum(counts.values()) == benchmark["samples"]
    assert benchmark["accuracy"] == pytest.approx((counts["tp"] + counts["tn"]) / benchmark["samples"], abs=1e-3)
    assert benchmark["false_positive_rate"] == pytest.approx(counts["fp"] / (counts["fp"] + counts["tn"]), abs=1e-3)


def test_short_text_uses_the_word_model_alone():
    report = DetectionService().analyse("The meeting moved to Friday because the room was taken. Bring the forms.")
    assert report["transformer"]["score"] is None
    assert str(compact_transformer.MIN_WORDS) in report["transformer"]["note"]
    assert report["uncertainty"]["confidence"] == "low"


def test_the_score_ignores_line_breaks_and_quote_styles():
    changed = AI_TEXT.replace(". ", ".\n\n").replace("'", "\u2019")
    assert DetectionService().score(changed) == DetectionService().score(AI_TEXT)


def test_long_and_unusual_texts_are_handled():
    long_text = " ".join([HUMAN_TEXT] * 120)
    assert compact_transformer.score_text(long_text)["windows"] == compact_transformer.MAX_WINDOWS
    for text in ("", "\u4f60\u597d " * 60, "!!! ??? " * 60, "x" * 5000):
        assert 0 <= DetectionService().score(text) <= 100


def test_missing_model_files_fall_back_to_the_style_formula(monkeypatch):
    monkeypatch.setattr("detection_engine.service.load_word_model", lambda: None)
    service = DetectionService(use_transformer=False)
    assert service.built_in is None
    report = service.analyse(AI_TEXT)
    assert report["calibration"]["active"] is False
    assert report["benchmark"] is None
    assert load_word_model() is not None


def test_a_chosen_checkpoint_that_cannot_run_is_reported_and_replaced(monkeypatch):
    monkeypatch.setenv("HUMANISEAI_TRANSFORMER_MODEL", "someone/large-detector")
    monkeypatch.setattr(transformer_detector, "transformer_available", lambda: False)
    result = transformer_detector.score_text(AI_TEXT)
    assert result["score"] is not None
    assert result["model"] == compact_transformer.MODEL_ID
    assert "someone/large-detector was not used" in result["note"]


# --- memory ---------------------------------------------------------------


def test_both_large_models_fit_a_computer_with_one_gigabyte_free():
    assert isolated.requirement(perplexity.MODEL_MB["gpt2"]) <= 1000
    assert isolated.requirement(providers.HF_MODEL_MB) <= 1000


def test_the_smaller_model_is_chosen_when_memory_is_short(monkeypatch):
    perplexity._load.cache_clear()
    limit = isolated.requirement(perplexity.MODEL_MB["distilgpt2"])
    monkeypatch.setattr(perplexity, "has_free_memory", lambda needed: needed <= limit)
    assert perplexity._choose_model("gpt2") == ("distilgpt2", 0)
    monkeypatch.setattr(perplexity, "has_free_memory", lambda needed: False)
    assert perplexity._choose_model("gpt2") == (None, limit)


def test_a_helper_process_is_used_when_memory_is_short(monkeypatch):
    monkeypatch.setattr(isolated, "roomy", lambda: True)
    here = isolated.call("os", "getpid", {})
    monkeypatch.setattr(isolated, "roomy", lambda: False)
    helper = isolated.call("os", "getpid", {})
    assert here == os.getpid() != helper
    assert isolated.call("os", "getpid", {}, loaded=True) == here


def test_helper_failures_are_reported_and_the_server_survives(monkeypatch):
    monkeypatch.setattr(isolated, "roomy", lambda: False)
    with pytest.raises(RuntimeError, match="FileNotFoundError"):
        isolated.call("os", "listdir", {"path": "/does/not/exist"})
    # What the server sees after the system stops the helper for using too much.
    killed = types.SimpleNamespace(stdout="", stderr="", returncode=-9)
    monkeypatch.setattr(isolated.subprocess, "run", lambda *args, **kwargs: killed)
    with pytest.raises(RuntimeError, match="ran out of memory"):
        isolated.call("os", "getpid", {})


def test_text_reaches_the_helper_unchanged(monkeypatch):
    monkeypatch.setattr(isolated, "roomy", lambda: False)
    text = "Ama said \u201cwoezor\u201d.\n\n\u4f60\u597d \U0001f600"
    assert isolated.call("json", "dumps", {"obj": text}) == json.dumps(text)


# --- downloads ------------------------------------------------------------


@pytest.fixture
def hub(monkeypatch):
    """A stand-in for huggingface_hub that records what is fetched."""
    fetched: list[str] = []
    module = types.ModuleType("huggingface_hub")
    module.list_repo_files = lambda model: ["config.json", "tokenizer.json", "tf_model.h5", "pytorch_model.bin",
                                            "model.safetensors", "onnx/model.onnx"]
    module.hf_hub_download = lambda model, name: fetched.append(name)
    module.try_to_load_from_cache = lambda model, name: f"/cache/{name}" if name in fetched else None
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    monkeypatch.setattr(model_store, "_threads", {})
    monkeypatch.setattr(model_store, "_errors", {})
    module.fetched = fetched
    return module


def test_first_use_downloads_in_the_background(hub):
    note = model_store.pending_note("a/model", 500)
    assert "Downloading a/model (about 500 MB" in note
    model_store._threads["a/model"].join(5)
    assert hub.fetched == ["config.json", "tokenizer.json", "model.safetensors"]
    assert model_store.pending_note("a/model") is None


def test_download_failure_is_explained(hub):
    def fail(model):
        raise OSError("Failed to resolve 'huggingface.co'")

    hub.list_repo_files = fail
    model_store.pending_note("a/model")
    model_store._threads["a/model"].join(5)
    assert "huggingface.co cannot be reached" in model_store.pending_note("a/model")


def test_downloads_can_be_switched_off(hub, monkeypatch):
    monkeypatch.setenv("HUMANISEAI_AUTO_DOWNLOAD", "0")
    assert "humaniseai detectors --download" in model_store.pending_note("a/model")
    assert hub.fetched == []


def test_unfinished_checks_are_not_cached():
    from backend.app.services.detection_service import _complete

    assert _complete({})
    assert _complete({"external_checks": [], "perplexity": {"available": False, "perplexity": None}})
    assert not _complete({"external_checks": [{"ok": False, "pending": True}]})
    assert not _complete({"external_checks": [], "perplexity": {"available": True, "perplexity": None}})


def test_labels_do_not_claim_to_recognise_mixed_texts():
    names = [load_built_in().category(score) for score in (95, 75, 50, 10)]
    assert names == ["Very likely AI-generated", "Likely AI-generated", "Unclear: could be either", "Likely human"]


def test_saved_results_expire_when_the_built_in_models_change():
    from backend.app.services.model_service import detector_fingerprint

    fingerprint = detector_fingerprint()
    for name in ("compact_detector.npz", "word_model.npz", "built_in.json"):
        assert name in fingerprint
