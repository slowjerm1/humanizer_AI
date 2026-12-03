"""Tests for the local-only writing utility service."""

import re

import pytest

from backend.app.services import local_writing_tools


def test_grammar_correction_protects_citations_and_numbers(monkeypatch):
    captured = {}

    def fake_run(prompt, model=None, max_tokens=2048):
        captured["prompt"] = prompt
        tokens = re.findall(r"HUMANISEAIKEEP\d{5}TOKEN", prompt)
        assert len(tokens) == 2
        return f"The corrected result is {tokens[0]} {tokens[1]}."

    monkeypatch.setattr(local_writing_tools, "_run", fake_run)
    result = local_writing_tools.grammar_correct(
        "The result are 12.5% (Davis et al., 2024)."
    )

    assert "12.5%" not in captured["prompt"]
    assert "(Davis et al., 2024)" not in captured["prompt"]
    assert result["text"] == "The corrected result is 12.5% (Davis et al., 2024)."
    assert result["task"] == "grammar"


def test_grammar_rejects_missing_protected_token(monkeypatch):
    monkeypatch.setattr(local_writing_tools, "_run", lambda *args, **kwargs: "A rewrite.")
    with pytest.raises(ValueError, match="altered or omitted"):
        local_writing_tools.grammar_correct("A total of 42 cases.")


def test_summary_uses_requested_length(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        local_writing_tools,
        "_run",
        lambda prompt, model=None, max_tokens=2048: captured.update(
            prompt=prompt, max_tokens=max_tokens
        ) or "A concise summary.",
    )
    result = local_writing_tools.summarize("Long source text.", "short", "test-model")

    assert "1-3 sentences" in captured["prompt"]
    assert captured["max_tokens"] == 1200
    assert result["text"] == "A concise summary."
    assert result["model"] == "test-model"


def test_translation_prompt_names_target_language(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        local_writing_tools,
        "_run",
        lambda prompt, model=None, max_tokens=2048: captured.update(prompt=prompt) or "Bonjour.",
    )
    result = local_writing_tools.translate("Hello.", "French")

    assert "into French" in captured["prompt"]
    assert result["target_language"] == "French"
    assert result["text"] == "Bonjour."


def test_translation_rejects_invalid_target_language():
    with pytest.raises(ValueError, match="target language"):
        local_writing_tools.translate("Hello.", " ")


def test_continuation_includes_context_and_requests_no_fabrication(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        local_writing_tools,
        "_run",
        lambda prompt, model=None, max_tokens=2048: captured.update(prompt=prompt) or "Next sentence.",
    )
    result = local_writing_tools.continue_text("The study found a difference.", "Sample size was 40.")

    assert "Sample size was 40." in captured["prompt"]
    assert "Do not invent sources" in captured["prompt"]
    assert result["text"] == "Next sentence."



def test_local_writing_tool_endpoints_are_registered():
    from backend.app.main import app

    paths = app.openapi()["paths"]
    assert "/api/v1/tools/grammar" in paths
    assert "/api/v1/tools/summarize" in paths
    assert "/api/v1/tools/translate" in paths
    assert "/api/v1/tools/continue" in paths



def test_refinement_uses_local_model_and_protects_citations(monkeypatch):
    from backend.app.services import refinement_service

    captured = {}

    class FakeAdapter:
        def __init__(self, host, model):
            captured["host"] = host
            captured["model"] = model

        def run_task(self, prompt, max_tokens):
            captured["prompt"] = prompt
            captured["max_tokens"] = max_tokens
            tokens = re.findall(r"HUMANISEAIKEEP\d{5}TOKEN", prompt)
            assert len(tokens) == 1
            return f"Revised wording {tokens[0]}."

    monkeypatch.setattr(refinement_service, "OllamaAdapter", FakeAdapter)
    result = refinement_service.refine_text(
        "The results are important (Smith et al., 2025).",
        task="natural",
        model="local-test",
    )

    assert captured["host"].startswith("http://127.0.0.1")
    assert captured["model"] == "local-test"
    assert "AI detection" in captured["prompt"]
    assert "(Smith et al., 2025)" not in captured["prompt"]
    assert result["text"] == "Revised wording (Smith et al., 2025)."
    assert result["task"] == "natural"


def test_refinement_rejects_unsupported_task():
    from backend.app.services import refinement_service

    with pytest.raises(ValueError, match="supported refinement"):
        refinement_service.refine_text("Some text.", task="detector-evasion")


def test_refinement_endpoint_is_registered():
    from backend.app.main import app

    assert "/api/v1/tools/refine" in app.openapi()["paths"]


def test_style_diagnostics_reports_phrase_hits_and_stylometry():
    from backend.app.services.style_diagnostics import analyse_style

    report = analyse_style(
        "Taken together, machine learning models identify patterns. "
        "The decision-making process supports actionable insights."
    )

    assert "machine learning models" in report["flagged_phrases"]
    assert "Taken together" in report["flagged_phrases"]
    assert report["metrics"]["sentence_count"] == 2
    assert "function_word_ratio" in report["metrics"]
    assert len(report["checks"]) == 13
    assert "not an AI-authorship verdict" in report["notice"]


def test_five_mode_refinement_returns_all_versions_and_protects_citations(monkeypatch):
    from backend.app.services import style_diagnostics

    prompts = []

    class FakeAdapter:
        def __init__(self, host, model):
            self.model = model

        def run_task(self, prompt, max_tokens):
            prompts.append(prompt)
            token = re.search(r"HUMANISEAIKEEP\d{5}TOKEN", prompt).group(0)
            return f"Revised version {token}."

    monkeypatch.setattr(style_diagnostics.ollama, "OllamaAdapter", FakeAdapter)
    result = style_diagnostics.refine_all_modes(
        "The finding is relevant (Brown et al., 2025).", "fake-local"
    )

    assert set(result["versions"]) == {
        "academic", "formal", "natural_scholarly", "concise", "expanded_analytical"
    }
    assert len(prompts) == 5
    assert result["versions"]["academic"].endswith("(Brown et al., 2025).")
    assert result["part_1_diagnostic"]["metrics"]["sentence_count"] == 1
    assert set(result["part_2_versions"]) == set(result["versions"])
    assert "complex_sentence_count" in result["part_3_stylometric_summary"]["academic"]
    assert result["model"] == "fake-local"


def test_style_diagnostic_and_multi_refine_routes_registered():
    from backend.app.main import app

    paths = app.openapi()["paths"]
    assert "/api/v1/tools/diagnose-style" in paths
    assert "/api/v1/tools/refine-all" in paths
