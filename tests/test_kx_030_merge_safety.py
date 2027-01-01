"""0.3.0 on top of the 0.2.2 hardening: the new KinetixAI tools and feeds keep 0.2.2's rules.

- The MCP tools that read kinetixai.ai (six in 0.3.0, seven with compare_papers in 0.4.0) fail closed (isError, nothing sent) when the settings
  file or the endpoint is refused, instead of falling back to the public site.
- find_researcher reads OpenAlex only, so it is not one of them.
- library_search and rag_ask stay off unless the server is started with their flags.
- feeds.get refuses the same way for the CLI commands (radar, venues, primers, atlas).
"""
from __future__ import annotations

import pytest

from kinetixai import config, feeds, mcp_server

from test_private_rag_boundary import _call

ENDPOINT_ARGS = {
    "trending_papers": {},
    "explain_paper": {"arxiv_id": "1706.03762"},
    "conference_deadlines": {},
    "venue_details": {"venue": "NeurIPS"},
    "list_primers": {},
    "list_atlas": {},
    "compare_papers": {"papers": ["1810.04805", "1907.11692"]},  # 0.4.0
}


def test_the_kinetixai_tools_are_endpoint_tools():
    assert mcp_server.ENDPOINT_TOOLS == set(ENDPOINT_ARGS)
    assert "find_researcher" not in mcp_server.ENDPOINT_TOOLS  # OpenAlex only


def test_public_tools_and_opt_in_private_tools():
    public = set(mcp_server.tool_names())
    assert set(ENDPOINT_ARGS) | {"find_researcher", "search_papers", "get_paper", "find_code", "find_models",
                                 "find_datasets", "read_paper", "ask_paper"} == public
    assert "library_search" not in public and "rag_ask" not in public
    assert "library_search" in mcp_server.tool_names(library_search=True)
    assert "rag_ask" in mcp_server.tool_names(private_rag=True)
    assert not {"notes_list", "notes_search", "notes_add"} & public
    assert {"notes_list", "notes_search"} <= set(mcp_server.tool_names(notes=True))
    assert "notes_add" not in mcp_server.tool_names(notes=True)
    assert "notes_add" in mcp_server.tool_names(notes_write=True)


@pytest.mark.parametrize("tool", sorted(ENDPOINT_ARGS))
def test_endpoint_tools_fail_closed_and_send_nothing(monkeypatch, tool):
    pytest.importorskip("mcp")
    sent = []
    import httpx
    monkeypatch.setattr(httpx.Client, "send", lambda self, *a, **k: sent.append(a) or (_ for _ in ()).throw(
        AssertionError("a request was sent")))
    monkeypatch.setattr(config, "load", lambda: config._refusal.append("the settings file (config.json) x") or {})
    err, out = _call(mcp_server.build_server(), tool, ENDPOINT_ARGS[tool])
    assert err and "will not guess which KinetixAI endpoint" in out["error"], (tool, out)
    assert not sent, tool


def test_registered_tools_match_tool_names():
    pytest.importorskip("mcp")
    import asyncio
    server = mcp_server.build_server()
    tools = asyncio.run(server.list_tools())
    tools = tools.tools if hasattr(tools, "tools") else tools
    assert {t.name for t in tools} == set(mcp_server.tool_names())


def test_explain_paper_rejects_an_empty_or_unparseable_id():
    pytest.importorskip("mcp")
    for bad in ("", "   ", "not an id"):
        err, out = _call(mcp_server.build_server(), "explain_paper", {"arxiv_id": bad})
        assert err and "arxiv_id" in out["error"], (bad, out)


def test_feeds_refuse_a_refused_settings_file(monkeypatch):
    monkeypatch.delenv("KINETIXAI_ENDPOINT", raising=False)
    monkeypatch.setattr(config, "refusal", lambda: "the settings file (config.json) x")
    monkeypatch.setattr(config, "endpoint_refusal", lambda: None)
    with pytest.raises(feeds.FeedError, match="will not guess which KinetixAI endpoint"):
        feeds.get("papers")


def test_feeds_refuse_a_refused_endpoint(monkeypatch):
    monkeypatch.setattr(config, "endpoint_refusal", lambda: "the endpoint setting x")
    with pytest.raises(feeds.FeedError, match="will not guess"):
        feeds.get("venues")
