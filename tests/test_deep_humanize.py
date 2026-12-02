"""Deep Humanize: prompts, verification, and the optional local-LLM path.

No test here needs a model or a network. The backend is a fake that returns a
canned reply, which is exactly the contract the real adapters satisfy: take a
system and user string, return text. The point of these tests is the guard rails
— a rewrite that drops a number, invents a citation, or drifts into two
sentences must never reach the user's document.
"""

from __future__ import annotations

import pytest

from backend.app.services import deep_service, llm_prompts
from backend.app.services.llm_backends import LlamaCppBackend, LLMResult, LLMUnavailable


class FakeBackend:
    name = "ollama"

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str, **_: object) -> LLMResult:
        self.calls.append((system, user))
        if isinstance(self.reply, Exception):
            raise self.reply
        return LLMResult(text=self.reply, backend=self.name, model="fake", prompt_tokens=1,
                         completion_tokens=1)

    def health(self) -> dict:
        return {"backend": self.name, "ok": True, "model_present": True}


def _json(sentence: str, changed: bool = True) -> str:
    import json

    return json.dumps({"rewritten": sentence, "changed": changed})


# ---------------------------------------------------------------- verification

def test_verify_accepts_a_clean_rewrite():
    ok, reasons = deep_service.verify_rewrite(
        "It is important to note that organisations use AI.",
        "Organisations rely on AI, a point worth noting.",
    )
    assert ok, reasons


@pytest.mark.parametrize(
    ("original", "candidate", "expected"),
    [
        ("Approval rose by 42% in 2019.", "Approval rose sharply in 2019.", "dropped the number"),
        ("Approval rose by 42%.", "Approval rose by 47 percent.", "number"),
        ("The finding is robust (Smith, 2019).", "The finding is robust.", "dropped the citation"),
        ("The finding is strong.", "The finding is strong (Smith, 2019).", "added a citation"),
        ("Morris reported a decline.", "The authors reported a decline.", "dropped the name"),
        ("The trial reduced costs.", "The trial reduced costs. It also saved time.", "more than one sentence"),
        ("The trial reduced costs.", "the trial reduced costs.", "capital letter"),
        ("The trial reduced costs.", "The trial.", "cut the sentence"),
    ],
)
def test_verify_rejects_damage(original: str, candidate: str, expected: str):
    ok, reasons = deep_service.verify_rewrite(original, candidate)
    assert not ok
    assert any(expected in reason for reason in reasons), reasons


def test_verify_rejects_a_new_grammar_defect():
    ok, reasons = deep_service.verify_rewrite(
        "The report notes a rise.", "The report also notes a rise."
    )
    assert not ok
    assert any("run_on" in reason for reason in reasons), reasons


def test_verify_ignores_a_defect_the_original_already_had():
    original = "The report also notes a rise."
    candidate = "The report also records a rise."
    ok, reasons = deep_service.verify_rewrite(original, candidate)
    assert ok, reasons


def test_verify_rejects_an_unchanged_sentence():
    ok, reasons = deep_service.verify_rewrite("The trial reduced costs.", "The trial reduced costs.")
    assert not ok and reasons


def test_verify_allows_a_rewrite_that_keeps_facts_and_punctuation():
    original = "Furthermore, the 2019 report (Smith, 2019) notes a 12% rise."
    candidate = "The 2019 report (Smith, 2019) notes a 12% rise."
    ok, reasons = deep_service.verify_rewrite(original, candidate)
    assert ok, reasons


# -------------------------------------------------------------------- selection

def test_plan_selects_by_threshold_and_skips_short_sentences():
    text = "AI changed things. " + "Organisations utilise AI technologies in order to facilitate decisions. " * 2
    result = deep_service.plan(text, threshold=0, max_sentences=5)
    short = [row for row in result["sentences"] if row["words"] < deep_service.MIN_WORDS]
    assert short, "the two-word sentence should be present"
    assert all(not row["selected"] for row in short)
    assert all("too short" in row["reason"] for row in short)


def test_plan_respects_the_cap_and_explains_the_remainder():
    text = " ".join(
        f"Sentence number {index} explains why organisations utilise AI in order to facilitate decisions."
        for index in range(1, 8)
    )
    result = deep_service.plan(text, threshold=0, max_sentences=2)
    assert len(result["selected"]) == 2
    overflow = [row for row in result["sentences"] if row["selected"] is False and "cap" in row["reason"]]
    assert len(overflow) == 5


def test_plan_skips_sentences_under_the_threshold():
    text = "The cat sat on the mat. Organisations utilise AI technologies in order to facilitate decisions."
    result = deep_service.plan(text, threshold=99, max_sentences=10)
    assert result["selected"] == []
    assert all(row["reason"] for row in result["sentences"])


# --------------------------------------------------------------------- prompts

def test_document_prompt_names_the_register_and_the_ban_list():
    system, user = llm_prompts.build_document_prompt("Some text.", "academic")
    assert "scholarly academic prose" in system
    assert "delve" in system and "paradigm shift" in system
    assert "Preserve every citation" in system
    assert "TEXT:\nSome text." in user


def test_sentence_prompt_asks_for_json_and_includes_context():
    system, user = llm_prompts.build_sentence_prompt(
        "It is important to note that costs rose.",
        "formal",
        context_before="Earlier sentence.",
        context_after="Later sentence.",
    )
    assert '"rewritten"' in system and "changed" in system
    assert "do not rewrite" in user
    assert "SENTENCE TO REWRITE:\nIt is important to note that costs rose." in user


def test_custom_instructions_reach_the_system_prompt():
    system, _ = llm_prompts.build_document_prompt(
        "Text.", "human_written", custom_instructions="Use British spelling."
    )
    assert "Use British spelling." in system


def test_revision_notes_reach_the_user_prompt():
    _, user = llm_prompts.build_document_prompt(
        "Text.", "academic", revision_notes=["Too uniform in rhythm", "Phrase: in conclusion"]
    )
    assert "Too uniform in rhythm" in user and "Phrase: in conclusion" in user


def test_parse_sentence_response_accepts_fenced_json():
    text, changed = llm_prompts.parse_sentence_response(
        '```json\n{"rewritten": "Costs rose.", "changed": true}\n```', "Costs were seen to rise."
    )
    assert text == "Costs rose." and changed is True


def test_parse_sentence_response_accepts_json_wrapped_in_prose():
    text, changed = llm_prompts.parse_sentence_response(
        'Sure. {"rewritten": "Costs rose.", "changed": true} Anything else?', "Costs were seen to rise."
    )
    assert text == "Costs rose." and changed is True


def test_parse_sentence_response_falls_back_to_plain_text():
    text, changed = llm_prompts.parse_sentence_response("  Costs rose.  ", "Costs were seen to rise.")
    assert text == "Costs rose." and changed is True


def test_parse_sentence_response_detects_a_refusal_to_change():
    text, changed = llm_prompts.parse_sentence_response(
        _json("Already human.", changed=False), "Already human."
    )
    assert changed is False


# -------------------------------------------------------------------- examples

def test_examples_are_loaded_from_asset_and_filtered():
    examples = llm_prompts.load_examples()
    if not examples:
        pytest.skip("ASSET writing examples are not built in this checkout")
    assert all(7 <= len(example.target.split()) <= 30 for example in examples)
    assert len({example.source for example in examples}) == len(examples)


def test_retrieval_prefers_on_topic_examples_and_is_deterministic():
    pool = tuple(
        llm_prompts.Example(
            source="The county borders the river to the north and the city to the south.",
            target="The county is north of the river and south of the city.",
            domain="geography",
        )
        for _ in range(1)
    ) + tuple(
        llm_prompts.Example(
            source="The research study measured student performance in university education.",
            target="The study measured how students performed at university.",
            domain="academic",
        )
        for _ in range(1)
    )
    picked = llm_prompts.retrieve_examples(
        "This study measured student performance in higher education.", "academic", limit=1, pool=pool
    )
    assert picked and picked[0].domain == "academic"
    again = llm_prompts.retrieve_examples(
        "This study measured student performance in higher education.", "academic", limit=1, pool=pool
    )
    assert [example.source for example in picked] == [example.source for example in again]


def test_retrieval_returns_a_default_demonstration_when_nothing_overlaps():
    pool = (llm_prompts.Example(source="Zebras migrate across the savannah each season.",
                                target="Zebras cross the savannah every season."),)
    picked = llm_prompts.retrieve_examples("Quantum chromodynamics", "academic", limit=2, pool=pool)
    assert len(picked) == 1


# ------------------------------------------------------------- the orchestration

def test_deep_humanize_accepts_a_good_rewrite(monkeypatch):
    original = ("It is important to note that organisations utilise AI in order to make "
                "decisions about staffing.")
    fake = FakeBackend(_json("It is worth noting that organisations use AI to make decisions "
                            "about staffing."))
    monkeypatch.setattr(deep_service, "get_backend", lambda name=None: fake)
    result = deep_service.deep_humanize(original, threshold=0)
    assert result["stats"]["accepted"] == 1
    assert result["text"] == "It is worth noting that organisations use AI to make decisions about staffing."
    assert result["rewrites"][0]["reasons"] == []


def test_deep_humanize_keeps_the_engine_output_when_the_model_damages_a_number(monkeypatch):
    fake = FakeBackend(_json("Approval rose sharply last year."))
    monkeypatch.setattr(deep_service, "get_backend", lambda name=None: fake)
    result = deep_service.deep_humanize(
        "Approval rose by 42% in 2019 across the three pilot sites.", threshold=0
    )
    rewrite = result["rewrites"][0]
    assert rewrite["accepted"] is False
    assert any("dropped the number" in reason for reason in rewrite["reasons"])
    assert "42%" in result["text"] or "42%" in rewrite["text"]


def test_deep_humanize_falls_back_to_the_engine_when_the_server_is_down(monkeypatch):
    fake = FakeBackend(LLMUnavailable("connection refused"))
    monkeypatch.setattr(deep_service, "get_backend", lambda name=None: fake)
    result = deep_service.deep_humanize(
        "It is important to note that organisations utilise AI in order to make decisions.",
        threshold=0,
    )
    assert result["stats"]["accepted"] == 0
    assert any("connection refused" in reason for reason in result["rewrites"][0]["reasons"])
    assert "important to note" not in result["text"].lower()


def test_deep_humanize_only_sends_selected_sentences(monkeypatch):
    fake = FakeBackend(_json("Organisations rely on AI to make decisions."))
    monkeypatch.setattr(deep_service, "get_backend", lambda name=None: fake)
    text = (
        "Organisations utilise AI technologies in order to facilitate decisions. "
        "This sentence is short. "
        "Researchers utilise statistical models in order to facilitate analysis."
    )
    result = deep_service.deep_humanize(text, threshold=0, max_sentences=1)
    assert len(fake.calls) == 1
    assert len(result["selection"]["selected"]) == 1
    assert len(result["selection"]["skipped"]) == 2
    assert all(item["reason"] for item in result["selection"]["skipped"])


def test_force_sentences_ignores_the_score(monkeypatch):
    fake = FakeBackend(_json("Organisations rely on AI to make decisions."))
    monkeypatch.setattr(deep_service, "get_backend", lambda name=None: fake)
    text = (
        "The cat sat on the mat in the early afternoon light. "
        "Organisations utilise AI technologies in order to facilitate decisions."
    )
    result = deep_service.deep_humanize(text, threshold=99, force_sentences=[0])
    assert result["selection"]["selected"] == [0]
    assert len(fake.calls) == 1


def test_deep_humanize_reports_scores_and_caveats(monkeypatch):
    fake = FakeBackend(_json("Organisations rely on AI to make decisions."))
    monkeypatch.setattr(deep_service, "get_backend", lambda name=None: fake)
    result = deep_service.deep_humanize(
        "It is important to note that organisations utilise AI in order to make decisions.",
        threshold=0,
    )
    assert 0 <= result["stats"]["score_before"] <= 100
    assert 0 <= result["stats"]["score_after"] <= 100
    assert result["caveats"] and "local estimate" in " ".join(result["caveats"])


# ---------------------------------------------------------------------- status

def test_status_explains_every_reason_it_is_not_ready(monkeypatch):
    # Settings is frozen; status reads llm_enabled through a shim so tests do not
    # have to rebuild the dataclass.
    monkeypatch.setattr(deep_service, "_llm_enabled", lambda: False)

    class Down(FakeBackend):
        def health(self) -> dict:
            return {"backend": "ollama", "ok": False, "url": "http://127.0.0.1:11434",
                    "error": "Connection refused"}

    monkeypatch.setattr(deep_service, "get_backend", lambda name=None: Down(""))
    status = deep_service.status()
    assert status["ready"] is False
    joined = " ".join(status["reasons"])
    assert "switched off" in joined and "Connection refused" in joined


def test_status_is_ready_when_enabled_and_reachable(monkeypatch):
    monkeypatch.setattr(deep_service, "_llm_enabled", lambda: True)
    monkeypatch.setattr(deep_service, "get_backend", lambda name=None: FakeBackend(""))
    status = deep_service.status()
    assert status["ready"] is True and status["reasons"] == []


# -------------------------------------------------------------------- backends

def test_llamacpp_posts_to_the_openai_compatible_route(monkeypatch):
    captured: dict = {}

    def fake_post(url, payload, timeout):
        captured.update(url=url, payload=payload, timeout=timeout)
        return {"model": "local", "choices": [{"message": {"content": '{"rewritten": "Costs rose."}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4}}

    monkeypatch.setattr("backend.app.services.llm_backends._post", fake_post)
    result = LlamaCppBackend(url="http://127.0.0.1:8080", model="local").generate("sys", "user")
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured["payload"]["messages"][0]["role"] == "system"
    assert result.text == '{"rewritten": "Costs rose."}'
    assert result.tokens == 16


def test_llamacpp_health_reports_failure_instead_of_raising(monkeypatch):
    import httpx

    def boom(*args, **kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr("backend.app.services.llm_backends.httpx.get", boom)
    health = LlamaCppBackend(url="http://127.0.0.1:8080").health()
    assert health["ok"] is False and "refused" in health["error"]


def test_unknown_backend_is_rejected_with_the_valid_names():
    from backend.app.services.llm_backends import get_backend

    with pytest.raises(LLMUnavailable) as excinfo:
        get_backend("gpt-5")
    assert "ollama" in str(excinfo.value) and "llamacpp" in str(excinfo.value)


def test_the_engine_fallback_is_always_available_without_a_model():
    fallback = llm_prompts.engine_baseline(
        "It is important to note that organisations utilise AI in order to make decisions."
    )
    assert "important to note" not in fallback.lower()


# ------------------------------------------------------------------------- API

def test_api_plan_returns_the_selection_without_a_model():
    from fastapi.testclient import TestClient

    from backend.app.main import app

    client = TestClient(app)
    response = client.post(
        "/api/v1/deep/plan",
        json={"text": "Organisations utilise AI technologies in order to facilitate decisions.",
              "threshold": 0},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["selected"] == [0]
    assert body["sentences"][0]["reason"] == ""


def test_api_rewrite_is_503_when_the_feature_is_off(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app.main import app

    monkeypatch.setattr(
        "backend.app.api.v1.assistant.settings",
        type("S", (), {"llm_enabled": False})(),
    )
    client = TestClient(app)
    response = client.post("/api/v1/deep/rewrite", json={"text": "A sentence about AI in industry."})
    assert response.status_code == 503
    assert "HUMANISEAI_LLM_ENABLED" in response.json()["detail"]


def test_api_rewrite_uses_the_preset_register(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app.main import app

    captured: dict = {}

    def fake_humanize(text, **kwargs):
        captured.update(kwargs)
        return {"text": text, "stats": {}}

    monkeypatch.setattr(
        "backend.app.api.v1.assistant.settings",
        type("S", (), {"llm_enabled": True})(),
    )
    monkeypatch.setattr("backend.app.api.v1.assistant.deep_service.deep_humanize", fake_humanize)
    client = TestClient(app)
    response = client.post(
        "/api/v1/deep/rewrite",
        json={"text": "A sentence about AI in industry.", "preset": "casual"},
    )
    assert response.status_code == 200
    assert captured["mode"] == "informal"


def test_api_rewrite_maps_a_model_outage_to_503(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app.main import app

    def boom(*args, **kwargs):
        raise LLMUnavailable("connection refused")

    monkeypatch.setattr(
        "backend.app.api.v1.assistant.settings",
        type("S", (), {"llm_enabled": True})(),
    )
    monkeypatch.setattr("backend.app.api.v1.assistant.deep_service.deep_humanize", boom)
    client = TestClient(app)
    response = client.post("/api/v1/deep/rewrite", json={"text": "A sentence about AI."})
    assert response.status_code == 503
    assert "connection refused" in response.json()["detail"]
