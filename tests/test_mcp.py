"""MCP server: the tools, resources and prompts are registered and callable.

The server is exercised through its own public API (``list_tools`` / ``call_tool``
/ ``list_resources`` / ``read_resource`` / ``list_prompts`` / ``get_prompt``), so
a regression in a tool signature or schema is caught here rather than at the
point an MCP host tries to call it.
"""

from __future__ import annotations

import asyncio
import json

import pytest


def _run(coro):
    return asyncio.run(coro)


def _payload(result) -> dict:
    """Normalise a tool result to a dict.

    FastMCP returns unstructured content (a list of text blocks whose text is
    JSON) for a plain ``dict`` return annotation, and a ``(content, structured)``
    pair when structured output is used. Accept both so the test does not pin the
    transport detail.
    """
    if isinstance(result, tuple):
        result = result[1]
    if isinstance(result, dict):
        return result
    for block in result:
        if getattr(block, "type", None) == "text":
            return json.loads(block.text)
    raise AssertionError(f"no text payload in {result!r}")


@pytest.fixture(scope="module", autouse=True)
def _prepared(client):
    # Starting the app creates and seeds the database the MCP tools read from.
    return client


def test_expected_tools_are_registered():
    from backend.app.mcp import server as mcp

    names = {tool.name for tool in _run(mcp.server.list_tools())}
    assert {
        "humanize",
        "detect_ai",
        "check_quality",
        "list_documents",
        "read_document",
        "rewrite_document",
        "search_library",
        "index_library",
        "submit_batch",
        "job_status",
        "run_eval_suite",
        "model_status",
    } <= names


def test_resources_and_prompts_are_registered():
    from backend.app.mcp import server as mcp

    resources = {str(resource.uri) for resource in _run(mcp.server.list_resources())}
    assert {
        "humaniseai://status",
        "humaniseai://prompts",
        "humaniseai://registry/models",
        "humaniseai://documents",
        "humaniseai://retrieval",
    } <= resources

    prompts = {prompt.name for prompt in _run(mcp.server.list_prompts())}
    assert "humanize_text" in prompts


def test_humanize_tool_returns_rewritten_text():
    from backend.app.mcp import server as mcp

    result = _payload(
        _run(
            mcp.server.call_tool(
                "humanize",
                {"text": "It is important to note that the results are significant."},
            )
        )
    )
    assert result["mode"] == "human_written"
    assert result["text"]
    assert result["trace_id"]
    assert "engine" in result


def test_detect_ai_tool_returns_a_report():
    from backend.app.mcp import server as mcp

    result = _payload(
        _run(
            mcp.server.call_tool(
                "detect_ai",
                {
                    "text": (
                        "Artificial intelligence has revolutionized the landscape of "
                        "modern education. Moreover, educators leverage data-driven insights."
                    )
                },
            )
        )
    )
    assert 0 <= result["score"] <= 100
    assert result["category"]
    assert "ai_generated" in result["probabilities"]


def test_check_quality_tool_audits_a_rewrite():
    from backend.app.mcp import server as mcp

    result = _payload(
        _run(
            mcp.server.call_tool(
                "check_quality",
                {
                    "original": "The 2019 pilot ran for eleven weeks across four schools.",
                    "revised": "The 2019 pilot ran for eleven weeks across four schools.",
                },
            )
        )
    )
    assert result["summary"]["status"] in {"pass", "review", "fail"}


def test_model_status_tool_includes_served_versions():
    from backend.app.mcp import server as mcp

    result = _payload(_run(mcp.server.call_tool("model_status", {})))
    assert result["writing_engine"]["name"]
    assert result["detection_engine"]["name"]
    assert "models" in result["served_versions"]


def test_status_resource_is_valid_json():
    from backend.app.mcp import server as mcp

    contents = list(_run(mcp.server.read_resource("humaniseai://status")))
    assert contents
    payload = json.loads(contents[0].content)
    assert payload["writing_engine"]["name"]


def test_humanize_text_prompt_mentions_the_passage():
    from backend.app.mcp import server as mcp

    prompt = _run(
        mcp.server.get_prompt("humanize_text", {"text": "Foo bar baz.", "mode": "academic"})
    )
    text = prompt.messages[0].content.text
    assert "Foo bar baz." in text
    assert "academic" in text
    assert "detect_ai" in text


def test_job_status_tool_reports_an_unknown_job():
    from backend.app.mcp import server as mcp

    result = _payload(_run(mcp.server.call_tool("job_status", {"job_id": "missing"})))
    assert "error" in result
