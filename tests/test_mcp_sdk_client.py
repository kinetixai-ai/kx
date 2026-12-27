"""A real MCP session driven by the official MCP Python SDK client over stdio
(not hand-written JSON-RPC), against `python -m kinetixai mcp`.

CI runs this file with the 2.x SDK and again with 1.x. The failure contract
under test is the MCP spec's (server/tools, "Error Handling"): provider,
network and input failures are tool execution errors (isError true) whose
JSON payload keeps `ok: false`.
"""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "papers.json"
# Every HTTP request from the server goes to a closed local port, so the
# network tools fail fast and offline, the way they do behind a blocked proxy.
DEAD_PROXY = "http://127.0.0.1:9"


def _g(obj, *names):
    """SDK 2.x uses snake_case attributes, 1.x camelCase."""
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    return None


def _is_error(res) -> bool:
    return bool(_g(res, "is_error", "isError"))


def _payload(res):
    """What a pre-0.2.2 consumer read: the JSON in the first text block."""
    return json.loads(res.content[0].text)


def _structured(res):
    return _g(res, "structured_content", "structuredContent")


def _env(tmp_path):
    from conftest import clean_env
    env = clean_env(KX_CONFIG_DIR=str(tmp_path / "c"), KX_DATA_DIR=str(tmp_path / "d"),
               KX_NO_KEYRING="1", HTTPS_PROXY=DEAD_PROXY, HTTP_PROXY=DEAD_PROXY, ALL_PROXY=DEAD_PROXY,
               https_proxy=DEAD_PROXY, http_proxy=DEAD_PROXY, all_proxy=DEAD_PROXY, NO_PROXY="", no_proxy="",
               OLLAMA_HOST="http://127.0.0.1:9")
    for var in ("GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN", "KX_TOKEN"):
        env.pop(var, None)
    return env


@pytest.fixture
def indexed_env(tmp_path):
    env = _env(tmp_path)
    for cmd in (["library", "add", "--from-file", str(FIXTURE)], ["rag", "index", "--no-embeddings"]):
        p = subprocess.run([sys.executable, "-m", "kinetixai", *cmd], env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
    return env


def _run(tmp_path, env, extra_args, calls):
    """Start the server, initialize, list tools, then make each call.
    A call that raises (a JSON-RPC error) is returned as the exception."""
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def session(errlog):
        params = StdioServerParameters(command=sys.executable, args=["-m", "kinetixai", "mcp", *extra_args], env=env)
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as s:
                init = await s.initialize()
                tools = (await s.list_tools()).tools
                out = {}
                for key, (name, args) in calls.items():
                    try:
                        out[key] = await s.call_tool(name, args)
                    except Exception as exc:  # noqa: BLE001 - a protocol error is what some calls test
                        out[key] = exc
                return init, tools, out

    # pytest replaces sys.stderr with an object that has no fileno, so give the server a real file.
    log = tmp_path / f"server-stderr{'-'.join(extra_args)}.log"
    with open(log, "w") as errlog:
        init, tools, out = asyncio.run(asyncio.wait_for(session(errlog), 90))
    return init, tools, out, log.read_text()


def test_sdk_client_initialize_list_and_offline_calls(tmp_path, indexed_env):
    init, tools, out, stderr = _run(tmp_path, indexed_env, ["--library-search"], {
        "lib": ("library_search", {"query": "attention", "limit": 5}),
        "rag_off": ("rag_ask", {"question": "what does LoRA freeze?", "k": 2, "use_llm": False}),
        "missing_arg": ("library_search", {"limit": 2}),
        "blank": ("library_search", {"query": "   "}),
    })
    # Quiet server: no per-request INFO lines in the client's MCP log, and no tracebacks.
    assert "INFO" not in stderr and "Traceback" not in stderr
    from kinetixai import __version__, mcp_server
    info = _g(init, "server_info", "serverInfo")
    assert (info.name, info.version) == ("kinetixai", __version__)  # not the SDK's version (1.x did that)
    assert {t.name for t in tools} == set(mcp_server.tool_names(library_search=True))
    schemas = {t.name: _g(t, "input_schema", "inputSchema") for t in tools}
    assert schemas["library_search"]["required"] == ["query"]
    assert "rag_ask" not in schemas

    lib = out["lib"]
    assert not _is_error(lib)
    assert [p["key"] for p in _payload(lib)["papers"]] == ["arxiv:2205.14135", "arxiv:1706.03762"]

    # --library-search does not turn on rag_ask: without --private-rag it is not offered at all, and calling it anyway is an
    # unknown tool (a protocol error or an isError result, depending on the SDK): no passages.
    off = out["rag_off"]
    assert isinstance(off, Exception) or _is_error(off)
    assert "LoRA" not in str(off) and "low-rank" not in str(off).lower()

    # Input failures: schema validation by the SDK, and kx's own checks.
    assert _is_error(out["missing_arg"])
    blank = out["blank"]
    assert _is_error(blank) and "query must not be empty" in _payload(blank)["error"]


def test_sdk_client_private_rag_opt_in(tmp_path, indexed_env):
    _, tools, out, _ = _run(tmp_path, indexed_env, ["--private-rag"], {
        "rag": ("rag_ask", {"question": "what does LoRA freeze?", "k": 2, "use_llm": False}),
    })
    from kinetixai import mcp_server
    assert {t.name for t in tools} == set(mcp_server.tool_names(private_rag=True))
    assert "library_search" not in {t.name for t in tools}  # --private-rag does not turn it on
    schemas = {t.name: _g(t, "input_schema", "inputSchema") for t in tools}
    assert schemas["rag_ask"]["properties"]["use_llm"]["type"] == "boolean"
    rag = out["rag"]
    assert not _is_error(rag)
    r = _payload(rag)
    assert r["local"] and r["passages"][0]["key"] == "arxiv:2106.09685"
    assert "ok" not in r  # success payloads are unchanged


def test_sdk_client_network_and_input_failures_are_tool_errors(tmp_path):
    env = _env(tmp_path)
    _, _, out, stderr = _run(tmp_path, env, [], {
        "search": ("search_papers", {"query": "attention is all you need", "limit": 3}),
        "paper": ("get_paper", {"id": "1706.03762"}),
        "code": ("find_code", {"paper": "1706.03762", "limit": 3}),
        "models": ("find_models", {"query": "bert", "limit": 3}),
        "datasets": ("find_datasets", {"query": "squad", "limit": 3}),
        "bad_id": ("get_paper", {"id": "not a paper id"}),
        "bad_sort": ("find_models", {"query": "bert", "sort": "bogus"}),
        "lib_off": ("library_search", {"query": "attention"}),
        "unknown": ("no_such_tool", {}),
    })
    assert "Traceback" not in stderr
    for key, field in (("search", "papers"), ("code", "repos"), ("models", "models"), ("datasets", "datasets")):
        res = out[key]
        assert _is_error(res), key
        p = _payload(res)
        # Backward compatible JSON: ok false, the error, the usual fields (empty), per-source warnings.
        assert p["ok"] is False and p[field] == [] and p["warnings"], (key, p)
        assert p["error"].startswith("no source could be reached"), (key, p)
        assert _structured(res) == p
        assert res.content[1].text.startswith(f"{dict(search='search_papers', code='find_code', models='find_models', datasets='find_datasets')[key]} failed:")
    paper = out["paper"]
    assert _is_error(paper) and _payload(paper)["ok"] is False and "unreachable" in _payload(paper)["error"]
    assert _is_error(out["bad_id"]) and "not an arXiv id" in _payload(out["bad_id"])["error"]
    assert _is_error(out["bad_sort"]) and "sort must be one of" in _payload(out["bad_sort"])["error"]
    # Without --library-search the library tool does not exist: an unknown tool, never entries.
    assert isinstance(out["lib_off"], Exception) or _is_error(out["lib_off"])
    # Unknown tool: the spec lists it as a JSON-RPC protocol error, but both SDKs' servers (1.30, 2.3)
    # answer with an isError result. That is SDK behaviour, not kx's; either way it is never a success.
    unknown = out["unknown"]
    assert isinstance(unknown, Exception) or _is_error(unknown)

