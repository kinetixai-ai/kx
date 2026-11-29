"""A real MCP session driven by the official MCP Python SDK client over stdio
(not hand-written JSON-RPC), against `python -m kinetixai mcp`."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "papers.json"


def _g(obj, *names):
    """SDK 2.x uses snake_case attributes, 1.x camelCase."""
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    return None


def _payload(res):
    sc = _g(res, "structured_content", "structuredContent")
    if sc:
        return sc["result"] if set(sc) == {"result"} else sc
    return json.loads(res.content[0].text)


def test_sdk_client_initialize_list_and_call(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = dict(os.environ, KX_CONFIG_DIR=str(tmp_path / "c"), KX_DATA_DIR=str(tmp_path / "d"),
               KX_NO_KEYRING="1")
    for cmd in (["library", "add", "--from-file", str(FIXTURE)], ["rag", "index", "--no-embeddings"]):
        p = subprocess.run([sys.executable, "-m", "kinetixai", *cmd], env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr

    async def session(errlog):
        params = StdioServerParameters(command=sys.executable, args=["-m", "kinetixai", "mcp"], env=env)
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as s:
                init = await s.initialize()
                tools = (await s.list_tools()).tools
                lib = await s.call_tool("library_search", {"query": "attention", "limit": 5})
                rag = await s.call_tool("rag_ask", {"question": "what does LoRA freeze?", "k": 2, "use_llm": False})
                bad = await s.call_tool("library_search", {"limit": 2})  # missing required query
                return init, tools, lib, rag, bad

    # pytest replaces sys.stderr with an object that has no fileno, so give the server a real file.
    with open(tmp_path / "server-stderr.log", "w") as errlog:
        init, tools, lib, rag, bad = asyncio.run(asyncio.wait_for(session(errlog), 60))
    # Quiet server: no per-request INFO lines in the client's MCP log.
    assert "INFO" not in (tmp_path / "server-stderr.log").read_text()
    from kinetixai import __version__, mcp_server
    info = _g(init, "server_info", "serverInfo")
    assert (info.name, info.version) == ("kinetixai", __version__)  # not the SDK's version (1.x did that)
    assert {t.name for t in tools} == set(mcp_server.TOOLS)
    schemas = {t.name: _g(t, "input_schema", "inputSchema") for t in tools}
    assert schemas["library_search"]["required"] == ["query"]
    assert schemas["rag_ask"]["properties"]["use_llm"]["type"] == "boolean"
    assert not _g(lib, "is_error", "isError")
    assert [p["key"] for p in _payload(lib)["papers"]] == ["arxiv:2205.14135", "arxiv:1706.03762"]
    r = _payload(rag)
    assert r["local"] and r["passages"][0]["key"] == "arxiv:2106.09685"
    assert _g(bad, "is_error", "isError")
