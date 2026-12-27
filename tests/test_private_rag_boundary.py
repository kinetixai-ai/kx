"""Private RAG over MCP: off by default, explicit opt-in, and confined.

"Account boundary" for a local CLI means: the server answers only from the
index in its own OS user's kx data directory (KX_DATA_DIR or the platform
default), only with passages from library entries or from files that still
resolve inside a folder the user indexed, and it sends no absolute path
(which names the OS user) and no document text to anything but the agent
that the user started it for. The KinetixAI cloud account is not involved:
rag_ask makes no network request at all when no local LLM is used.
"""
import json
import os
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from kinetixai import cli, config, mcp_server, services
from kinetixai.rag import index as rag_index

runner = CliRunner()
CANARY = "ZEBRA-CANARY-7731"
POSIX = hasattr(os, "getuid")


@pytest.fixture
def notes(tmp_path):
    root = tmp_path / "notes"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "lora.md").write_text("LoRA freezes the pretrained weights and trains low-rank adapters.")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text(f"The private canary phrase is {CANARY}.")
    return root, outside / "secret.md"


# ── off by default, explicit opt-in ──────────────────────────────────────

def test_rag_ask_is_not_offered_by_default():
    assert "rag_ask" not in mcp_server.tool_names()
    assert "rag_ask" not in mcp_server.TOOLS
    assert "rag_ask" in mcp_server.tool_names(private_rag=True)
    data = json.loads(runner.invoke(cli.app, ["mcp", "--json"]).stdout)
    assert "rag_ask" not in data["tools"] and data["private_rag"] is False
    on = json.loads(runner.invoke(cli.app, ["mcp", "--json", "--private-rag"]).stdout)
    assert "rag_ask" in on["tools"] and on["private_rag"] is True
    assert on["command"][-1] == "--private-rag"


def _registered(server) -> set[str]:
    import asyncio
    return {t.name for t in asyncio.run(server.list_tools())}


def test_server_registers_rag_ask_only_with_opt_in():
    pytest.importorskip("mcp")
    assert _registered(mcp_server.build_server()) == set(mcp_server.TOOLS)
    assert _registered(mcp_server.build_server(private_rag=True)) == set(mcp_server.TOOLS) | {"rag_ask"}


def test_generated_configs_only_carry_the_flag_when_asked():
    for client in mcp_server.CLIENTS:
        assert "--private-rag" not in mcp_server.config_snippet(client)["snippet"], client
        assert "--private-rag" in mcp_server.config_snippet(client, private_rag=True)["snippet"], client


# ── confinement to what the user indexed ─────────────────────────────────

def _texts(res: dict) -> str:
    return json.dumps(res["passages"])  # the question itself may contain the canary


def test_symlink_out_of_an_indexed_folder_is_not_indexed(notes):
    root, secret = notes
    try:
        (root / "sub" / "link.md").symlink_to(secret)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    summary = rag_index.build(extra_paths=[str(root)], embeddings=False)
    assert any("links outside the indexed folder" in w for w in summary["warnings"])
    assert all(str(secret.parent) not in w for w in summary["warnings"])
    assert CANARY not in rag_index.index_path().read_text()
    res = services.rag_ask(f"canary phrase {CANARY}", k=5, llm=False, confined=True)
    assert CANARY not in _texts(res)


def _plant(doc: dict, text: str) -> None:
    """Simulate an edited or planted index: a doc the user never indexed."""
    p = rag_index.index_path()
    idx = json.loads(p.read_text())
    idx["docs"].append(doc)
    idx["chunks"].append({"doc": len(idx["docs"]) - 1, "page": None, "text": text, "h": "x"})
    p.write_text(json.dumps(idx))


@pytest.mark.parametrize("how", ["outside", "traversal", "unknown-kind"])
def test_confined_answers_ignore_documents_outside_the_indexed_roots(notes, how):
    root, secret = notes
    rag_index.build(extra_paths=[str(root)], embeddings=False)
    path = {"outside": str(secret), "traversal": str(root / "sub" / ".." / ".." / "outside" / "secret.md"),
            "unknown-kind": str(root / "sub" / "lora.md")}[how]
    kind = "remote" if how == "unknown-kind" else "file"
    _plant({"key": "file:secret.md", "title": "secret.md", "path": path, "kind": kind},
           f"The private canary phrase is {CANARY}.")
    confined = services.rag_ask(f"private canary phrase {CANARY} LoRA weights", k=5, llm=False, confined=True)
    assert CANARY not in _texts(confined)
    assert confined["passages"] and confined["passages"][0]["key"] == "file:lora.md"
    # The CLI (the user reading their own index on their own terminal) is unchanged.
    own = services.rag_ask(f"private canary phrase {CANARY} LoRA weights", k=5, llm=False)
    assert CANARY in _texts(own)


def test_confined_answers_carry_no_absolute_paths(notes, tmp_path):
    root, _ = notes
    rag_index.build(extra_paths=[str(root)], embeddings=False)
    res = services.rag_ask("what does LoRA freeze?", k=3, llm=False, confined=True)
    assert res["passages"][0]["path"] == "sub/lora.md"
    assert str(tmp_path) not in _texts(res)
    assert str(Path.home()) not in _texts(res) or str(Path.home()) in ("/", "")
    # The CLI keeps the full path for the user.
    assert services.rag_ask("what does LoRA freeze?", k=3, llm=False)["passages"][0]["path"].startswith(str(root.resolve()))


def test_library_pdf_paths_are_reduced_to_the_file_name(tmp_path):
    doc = {"key": "arxiv:1", "title": "t", "path": str(tmp_path / "pdfs" / "x.pdf"), "kind": "library"}
    assert rag_index._allowed(doc, []) == "x.pdf"
    assert rag_index._allowed({"kind": "file", "path": None}, [tmp_path]) is False


@pytest.mark.skipif(not POSIX, reason="POSIX file ownership")
def test_index_of_another_os_user_is_refused(notes, monkeypatch):
    root, _ = notes
    rag_index.build(extra_paths=[str(root)], embeddings=False)
    real = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real + 4242)
    with pytest.raises(rag_index.RagError) as exc:
        services.rag_ask("LoRA", llm=False, confined=True)
    assert "another OS user" in str(exc.value) and str(config.data_dir()) not in str(exc.value)
    # Over MCP that is a tool error with the same path-free message.
    res = mcp_server._tool()(lambda: services.rag_ask("LoRA", llm=False, confined=True))()
    assert res.isError if hasattr(res, "isError") else res.is_error
    assert str(config.data_dir()) not in json.dumps(res.structuredContent if hasattr(res, "structuredContent")
                                                    else res.structured_content)


@pytest.mark.skipif(not POSIX or sys.platform == "win32", reason="POSIX permissions")
def test_index_and_library_are_owner_only(notes):
    root, _ = notes
    rag_index.build(extra_paths=[str(root)], embeddings=False)
    assert rag_index.index_path().stat().st_mode & 0o077 == 0
    assert rag_index.index_path().parent.stat().st_mode & 0o077 == 0
    from kinetixai import library
    library.save([])
    lib = next(config.data_dir().glob("library*.json"))
    assert lib.stat().st_mode & 0o077 == 0


def test_rag_ask_makes_no_network_request_even_when_signed_in(notes, mock_http, monkeypatch):
    root, _ = notes
    rag_index.build(extra_paths=[str(root)], embeddings=False)
    monkeypatch.setenv("KX_TOKEN", "kx_test_token_not_real")
    seen = mock_http(lambda r: (_ for _ in ()).throw(AssertionError(f"unexpected request to {r.url}")))
    res = services.rag_ask("what does LoRA freeze?", k=2, llm=False, confined=True)
    assert res["passages"] and seen == []


# ── errors sent to the agent do not carry paths ─────────────────────────

def test_tool_errors_do_not_leak_file_paths(tmp_path):
    pytest.importorskip("mcp")
    target = tmp_path / "private" / "thesis.md"

    def boom():
        raise PermissionError(13, "Permission denied", str(target))

    def home():
        raise RuntimeError(f"could not read {Path.home()}/papers/draft.md")

    for fn in (boom, home):
        res = mcp_server._tool()(fn)()
        dumped = json.dumps([c.text for c in res.content])
        assert str(target) not in dumped and "thesis.md" not in dumped
        if len(str(Path.home())) > 1:
            assert str(Path.home()) not in dumped
