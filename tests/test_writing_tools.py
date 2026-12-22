"""Grammar Checker, Summarizer, Writing Assistant and the interactive Paraphraser."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ai_engine.proofreader import correct, find_issues, proofread
from ai_engine.summarizer import summarize
from ai_engine.writing_review import review
from backend.app.main import app
from backend.app.services.interactive_service import build_tokens

ESSAY = (
    "Social media has changed how people share news. Platforms reach billions of users every day.\n\n"
    "However, misinformation spreads quickly on these platforms, and it weakens public trust. "
    "For example, false health claims reached millions of readers in 2020. "
    "Studies show that corrections rarely reach the same audience.\n\n"
    "Privacy is another concern, because companies collect personal data without clear consent. "
    "Therefore, governments should regulate how platforms handle data while protecting free expression."
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(("wrong", "right"), [
    ("He recieved the letter.", "He received the letter."),
    ("The goverment definately agreed.", "The government definitely agreed."),
    ("Their is a problem with it.", "There is a problem with it."),
    ("The the results are clear.", "The results are clear."),
    ("She have finished the work.", "She has finished the work."),
    ("They should of called.", "They should have called."),
    ("They were using there phones.", "They were using their phones."),
    ("I don't have acess to it.", "I don't have access to it."),
    ("He is a honest man and an useful friend.", "He is an honest man and a useful friend."),
    ("I go to school everyday.", "I go to school every day."),
])
def test_common_mistakes_are_fixed(wrong, right):
    assert correct(wrong)[0] == right


@pytest.mark.parametrize("text", [
    "This results in better care.",
    "The people of Ghana, whose schools are here, have many student groups.",
    "She let him go before the committee chair spoke.",
    "It's clear that its value has grown since 1990.",
    "The everyday tasks are done, and there are few left.",
    "Kwame Nkrumah studied at Lincoln University in Pennsylvania.",
])
def test_correct_sentences_are_left_alone(text):
    assert correct(text) == (text, 0)


def test_issue_positions_point_at_the_mistake():
    text = "Good 👍 work. He recieved it."
    issue = next(issue for issue in find_issues(text) if issue.category == "spelling")
    assert text[issue.offset:issue.offset + issue.length] == "recieved"
    assert issue.replacements[0] == "received"


def test_dialects_and_ignored_words():
    text = "The colour of the center."
    assert not [issue for issue in find_issues(text, "any") if issue.category == "spelling"]
    assert [issue.text for issue in find_issues(text, "en-GB") if issue.category == "spelling"] == ["center"]
    assert [issue.text for issue in find_issues(text, "en-US") if issue.category == "spelling"] == ["colour"]
    assert find_issues("He uses Qwertify daily and qwertifies text.", ignore=frozenset({"qwertify", "qwertifies"})) == []


def test_score_falls_with_mistakes_but_not_to_zero_at_once():
    clean, some = proofread("The plan is clear and it works.")["score"], proofread("The plan is clear adn it works.")["score"]
    assert clean == 100
    assert 40 < some < 100


@pytest.mark.parametrize("length", ["short", "medium", "detailed"])
def test_summary_only_uses_sentences_from_the_text(length):
    result = summarize(ESSAY, length)
    assert result["summary"]
    assert result["summary_words"] <= result["original_words"]
    for source in result["bullets"]:
        assert source.rstrip(".").lower()[-40:] in ESSAY.lower()


def test_summary_focus_changes_what_is_kept():
    assert "misinformation" in summarize(ESSAY, "short", "misinformation")["summary"].lower()
    assert "privacy" in summarize(ESSAY, "short", "privacy")["summary"].lower()


def test_review_points_at_problems_for_the_audience():
    text = ("Studies show that kids can't focus. " + ESSAY.replace("because", "due to the fact that")
            + " In order to fix this, we recieved advice.")
    academic = review(text, "academic")
    titles = " ".join(item["title"] for item in academic["suggestions"])
    assert "without a source" in titles and "contraction" in titles and "mistake" in titles
    assert academic["scores"]["correctness"] < 100
    for item in academic["suggestions"]:
        if "replacement" in item:
            assert text[item["offset"]:item["offset"] + item["length"]].strip()
    assert "contraction" not in " ".join(item["title"] for item in review(text, "general")["suggestions"])


def test_tokens_rebuild_the_output_and_can_be_undone():
    source = "We need to allow everyone to understand the main goal, for example."
    output = "We have to let everyone understand the main aim, for instance."
    tokens, changed = build_tokens(source, output)
    assert "".join(token["text"] for token in tokens) == output
    undone = "".join(token["original"] if token["changed"] else token["text"] for token in tokens)
    assert undone == source
    assert changed >= 4
    assert any(token["changed"] and token["original"] == "for example" for token in tokens)


def test_undo_restores_removed_words():
    source, output = "This is really a very good plan.", "This is a good plan."
    tokens, _ = build_tokens(source, output)
    assert "".join(token["text"] for token in tokens) == output
    assert "".join(token["original"] if token["changed"] else token["text"] for token in tokens) == source


def test_grammar_route(client):
    response = client.post("/api/v1/grammar/check", json={"text": "He recieved teh letter.", "dialect": "en-GB"})
    assert response.status_code == 200
    body = response.json()
    assert body["corrected"] == "He received the letter."
    assert body["issue_count"] == 2
    assert client.post("/api/v1/grammar/check", json={"text": "x", "dialect": "fr"}).status_code == 422


def test_summary_and_review_routes(client):
    summary = client.post("/api/v1/summarize", json={"text": ESSAY, "length": "short", "focus": "privacy"})
    assert summary.status_code == 200 and "rivacy" in summary.json()["summary"]
    report = client.post("/api/v1/writing/review", json={"text": ESSAY, "audience": "business"})
    assert report.status_code == 200 and set(report.json()["scores"]) == {"correctness", "clarity", "concision", "variety"}


def test_interactive_paraphrase_route(client):
    text = "We need to improve our current workflow and reduce common problems. Many people often agree."
    body = client.post("/api/v1/paraphrase/interactive", json={
        "text": text, "paraphrase_mode": "Creative", "strength": 4, "frozen_terms": ["workflow", "often"],
    }).json()
    assert "".join(token["text"] for token in body["tokens"]) == body["plainText"]
    assert body["plainText"] != text
    assert "workflow" in body["plainText"] and "often" in body["plainText"]
    assert 0 < body["stats"]["changePercentage"] < 100
    changed = [token for token in body["tokens"] if token["changed"]]
    assert changed and all(token["original"] in token["alternatives"] for token in changed)
    bad = client.post("/api/v1/paraphrase/interactive", json={"text": text, "paraphrase_mode": "Nope"})
    assert bad.status_code == 400


def test_compare_modes_route(client):
    body = client.post("/api/v1/paraphrase/compare", json={"text": "We need to use it, and many people often do."}).json()
    assert [item["mode"] for item in body["comparisons"]] == ["Standard", "Fluency", "Formal", "Creative"]
    assert all(item["plainText"] for item in body["comparisons"])
