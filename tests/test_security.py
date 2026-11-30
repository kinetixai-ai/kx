"""Security regression tests for 0.3.0: file access, output paths, MCP
file-tool opt-in, symlinks, remote URLs, resource limits and personal paths.

Every test is offline. Symlink and FIFO tests skip on Windows, where
creating symlinks needs Developer Mode or admin rights and FIFOs do not exist.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from kinetixai import cli, mcp_server, safety, urlguard
from kinetixai.models import Paper
from kinetixai.primers import builder as b, ingest
from kinetixai.primers.builder import BuildRequest
from kinetixai.safety import LimitError, PathPolicy, PathPolicyError

runner = CliRunner()
REPO = Path(__file__).resolve().parent.parent

needs_symlinks = pytest.mark.skipif(
    sys.platform == "win32", reason="symlinks need Developer Mode or admin rights on Windows")
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="FIFOs do not exist on Windows")


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """allowed/ (authorized), outside/ (not), cwd = allowed/."""
    monkeypatch.delenv("KX_ALLOWED_DIRS", raising=False)
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    (allowed / "notes.md").write_text("# Notes\nKernel fusion keeps tiles in SRAM.", encoding="utf-8")
    (outside / "secret.md").write_text("TOP SECRET", encoding="utf-8")
    monkeypatch.chdir(allowed)
    return allowed, outside


def _no_research(monkeypatch):
    monkeypatch.setattr(b, "_research", lambda topic, limit, warnings, relevance=0.18: [])


# ── 4. authorized directories ─────────────────────────────────────────────

def test_cli_policy_defaults_to_cwd(layout):
    allowed, outside = layout
    pol = PathPolicy.cli()
    assert pol.input_roots == (Path(os.path.realpath(allowed)),)
    path, data = pol.read_input("notes.md")
    assert b"Kernel fusion" in data and path.name == "notes.md"
    with pytest.raises(PathPolicyError, match="outside the authorized"):
        pol.read_input(str(outside / "secret.md"))


def test_cli_policy_allowed_dirs_from_env_and_config(layout, monkeypatch):
    allowed, outside = layout
    monkeypatch.setenv("KX_ALLOWED_DIRS", str(outside))
    assert PathPolicy.cli().read_input(str(outside / "secret.md"))[1] == b"TOP SECRET"
    monkeypatch.delenv("KX_ALLOWED_DIRS")
    assert runner.invoke(cli.app, ["config", "set", "allowed_dirs", str(outside)]).exit_code == 0
    assert PathPolicy.cli().read_input(str(outside / "secret.md"))[1] == b"TOP SECRET"


def test_mcp_policy_authorizes_nothing_by_default(layout):
    pol = PathPolicy.mcp()
    assert pol.input_roots == () and pol.output_roots == ()
    with pytest.raises(PathPolicyError, match="no authorized directories"):
        pol.read_input("notes.md")             # not even the server's cwd
    with pytest.raises(PathPolicyError, match="no authorized output"):
        pol.output_dir("primers")


def test_mcp_policy_reads_relative_inside_allow_dir_and_writes_under_output(layout, tmp_path):
    allowed, _ = layout
    out = tmp_path / "out"
    out.mkdir()
    pol = PathPolicy.mcp([str(allowed)], str(out))
    assert pol.read_input("notes.md")[1].startswith(b"# Notes")
    made = pol.output_dir("primers/run1")
    assert made == Path(os.path.realpath(out)) / "primers" / "run1" and made.is_dir()


def test_mcp_output_defaults_to_first_allowed_dir(layout):
    allowed, _ = layout
    pol = PathPolicy.mcp([str(allowed)])
    assert pol.output_dir("primers").parent == Path(os.path.realpath(allowed))


def test_allow_dir_roots_are_realpaths(tmp_path, monkeypatch):
    monkeypatch.delenv("KX_ALLOWED_DIRS", raising=False)
    real = tmp_path / "real"
    real.mkdir()
    pol = PathPolicy.mcp([str(tmp_path / "real" / "." )])
    assert pol.input_roots == (Path(os.path.realpath(real)),)


# ── 5. traversal and path shapes ──────────────────────────────────────────

BAD_ALWAYS = ["../outside/secret.md", "a/../../outside/secret.md", "..\\outside\\secret.md",
              "~/secret.md", "~root/secret.md", "\\\\server\\share\\secret.md",
              "//server/share/secret.md", "notes\x00.md", "", "   "]
BAD_MCP = ["/etc/passwd", "\\etc\\passwd", "C:\\Windows\\win.ini", "C:/Windows/win.ini", "C:secret.md"]


@pytest.mark.parametrize("raw", BAD_ALWAYS)
def test_traversal_and_special_paths_rejected_everywhere(layout, raw):
    allowed, _ = layout
    for pol in (PathPolicy.cli(), PathPolicy.mcp([str(allowed)])):
        with pytest.raises(PathPolicyError):
            pol.read_input(raw)
        with pytest.raises(PathPolicyError):
            pol.output_dir(raw)


@pytest.mark.parametrize("raw", BAD_MCP)
def test_absolute_and_drive_paths_rejected_for_mcp(layout, raw):
    allowed, _ = layout
    pol = PathPolicy.mcp([str(allowed)])
    with pytest.raises(PathPolicyError):
        pol.read_input(raw)
    with pytest.raises(PathPolicyError):
        pol.output_dir(raw)


@pytest.mark.skipif(sys.platform == "win32", reason="drive paths are real absolute paths on Windows")
def test_drive_paths_rejected_for_cli_on_posix(layout):
    with pytest.raises(PathPolicyError, match="Windows drive"):
        PathPolicy.cli().read_input("C:\\Windows\\win.ini")


def test_cli_accepts_absolute_path_inside_root(layout):
    allowed, _ = layout
    assert PathPolicy.cli().read_input(str(allowed / "notes.md"))[1].startswith(b"# Notes")


def test_cli_output_outside_roots_rejected(layout):
    _, outside = layout
    with pytest.raises(PathPolicyError, match="outside the authorized output"):
        PathPolicy.cli().output_dir(str(outside / "dist"))
    assert not (outside / "dist").exists()


# ── 6. symlinks ───────────────────────────────────────────────────────────

@needs_symlinks
def test_symlinked_file_escaping_root_rejected(layout):
    allowed, outside = layout
    (allowed / "link.md").symlink_to(outside / "secret.md")
    for pol in (PathPolicy.cli(), PathPolicy.mcp([str(allowed)])):
        with pytest.raises(PathPolicyError, match="symlink"):
            pol.read_input("link.md")


@needs_symlinks
def test_symlinked_parent_dir_escaping_root_rejected(layout):
    allowed, outside = layout
    (allowed / "docs").symlink_to(outside, target_is_directory=True)
    for pol in (PathPolicy.cli(), PathPolicy.mcp([str(allowed)])):
        with pytest.raises(PathPolicyError, match="symlink"):
            pol.read_input("docs/secret.md")


@needs_symlinks
def test_symlink_inside_root_is_not_followed_either(layout):
    """No symlink below a root is followed, even one that points back inside:
    that is what makes the check safe against a link swapped in later."""
    allowed, _ = layout
    (allowed / "alias.md").symlink_to(allowed / "notes.md")
    with pytest.raises(PathPolicyError, match="symlink"):
        PathPolicy.mcp([str(allowed)]).read_input("alias.md")


@needs_symlinks
def test_absolute_path_through_symlinked_parent_is_judged_by_its_real_location(layout):
    """CLI absolute paths: the folder's real location decides. A link into
    the root reads the in-root file; a link out of it is refused."""
    allowed, outside = layout
    (outside / "into").symlink_to(allowed, target_is_directory=True)
    assert PathPolicy.cli().read_input(str(outside / "into" / "notes.md"))[1].startswith(b"# Notes")
    (allowed / "out").symlink_to(outside, target_is_directory=True)
    with pytest.raises(PathPolicyError, match="outside the authorized"):
        PathPolicy.cli().read_input(str(allowed / "out" / "secret.md"))
    (allowed / "final.md").symlink_to(outside / "secret.md")
    with pytest.raises(PathPolicyError, match="symlink"):
        PathPolicy.cli().read_input(str(allowed / "final.md"))


@needs_symlinks
def test_symlinked_output_dir_rejected(layout):
    allowed, outside = layout
    (allowed / "dist").symlink_to(outside, target_is_directory=True)
    for pol in (PathPolicy.cli(), PathPolicy.mcp([str(allowed)])):
        with pytest.raises(PathPolicyError, match="symlink"):
            pol.output_dir("dist/primers")
    assert not (outside / "primers").exists()


@needs_symlinks
def test_existing_output_file_symlink_not_written_through(layout, monkeypatch):
    """A planted out_dir/<slug>.html -> ~/.bashrc must not be overwritten."""
    allowed, outside = layout
    _no_research(monkeypatch)
    victim = outside / "victim.txt"
    victim.write_text("keep me", encoding="utf-8")
    (allowed / "dist").mkdir()
    (allowed / "dist" / "planted.html").symlink_to(victim)
    req = BuildRequest(topic="Planted", pages=1, pdfs=0, engine="outline", out_dir="dist")
    with pytest.raises(PathPolicyError, match="symlink"):
        b.build(req)
    assert victim.read_text(encoding="utf-8") == "keep me"


@needs_symlinks
def test_copy_to_does_not_write_through_symlinks(layout, monkeypatch):
    allowed, outside = layout
    _no_research(monkeypatch)
    victim = outside / "victim.json"
    victim.write_text("keep me", encoding="utf-8")
    (allowed / "copy").mkdir()
    (allowed / "copy" / "linked.json").symlink_to(victim)
    res = b.build(BuildRequest(topic="Linked", pages=1, pdfs=0, jsons=1, engine="outline",
                               out_dir="dist", copy_to=allowed / "copy"))
    assert victim.read_text(encoding="utf-8") == "keep me"
    assert any("symlink" in w for w in res.warnings)


@posix_only
def test_fifo_and_devices_rejected(layout):
    allowed, _ = layout
    os.mkfifo(allowed / "pipe.md")
    with pytest.raises(PathPolicyError, match="not a regular file"):
        PathPolicy.cli().read_input("pipe.md")   # O_NONBLOCK: no hang


def test_directory_is_not_a_file(layout):
    allowed, _ = layout
    (allowed / "folder.md").mkdir()
    with pytest.raises((PathPolicyError, IsADirectoryError, OSError)):
        PathPolicy.cli().read_input("folder.md")


# ── 1. convert_document / ingest: unrestricted file read ──────────────────

def test_ingest_reads_only_inside_policy(layout):
    allowed, outside = layout
    pol = PathPolicy.mcp([str(allowed)])
    assert "Kernel fusion" in ingest.load("notes.md", "t", policy=pol).text
    for raw in ("../outside/secret.md", str(outside / "secret.md"), "/etc/passwd.txt"):
        with pytest.raises(ingest.IngestError):
            ingest.load(raw, "t", policy=pol)


def test_ingest_unsupported_file_type_is_not_read(layout):
    allowed, _ = layout
    (allowed / "id_rsa").write_text("key", encoding="utf-8")
    with pytest.raises(ingest.IngestError):
        ingest.load("id_rsa", "t", policy=PathPolicy.cli())


def test_cli_convert_refuses_file_outside_cwd(layout):
    _, outside = layout
    for src in (str(outside / "secret.md"), "../outside/secret.md"):
        res = runner.invoke(cli.app, ["convert", src, "--engine", "outline", "--pdfs", "0"])
        assert res.exit_code == 1, res.output
        assert "Traceback" not in res.output
        assert "TOP SECRET" not in res.output


def test_cli_convert_inside_cwd_still_works(layout, monkeypatch):
    allowed, _ = layout
    _no_research(monkeypatch)
    res = runner.invoke(cli.app, ["convert", "notes.md", "--engine", "outline", "--pdfs", "0",
                                  "--json-bundles", "1", "--json"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout)
    assert Path(out["json"][0]).resolve().is_relative_to(allowed.resolve())


# ── 2. build_primer: unrestricted output paths ────────────────────────────

def test_build_refuses_out_dir_outside_before_any_model_call(layout, monkeypatch):
    _, outside = layout
    called = []
    monkeypatch.setattr(b, "_research", lambda *a, **k: called.append(1) or [])
    with pytest.raises(PathPolicyError):
        b.build(BuildRequest(topic="T", pages=1, pdfs=0, engine="outline", out_dir=outside / "x"))
    with pytest.raises(PathPolicyError):
        b.build(BuildRequest(topic="T", pages=1, pdfs=0, engine="outline", out_dir="../outside/x"))
    assert called == [] and not (outside / "x").exists()


def test_build_refuses_copy_to_outside(layout, monkeypatch):
    _, outside = layout
    _no_research(monkeypatch)
    with pytest.raises(PathPolicyError):
        b.build(BuildRequest(topic="T", pages=1, pdfs=0, engine="outline", out_dir="dist",
                             copy_to=outside / "copy"))
    assert not (outside / "copy").exists()


def test_cli_explicit_copy_to_is_authorized(layout, monkeypatch):
    """--copy-to you type yourself is your own second home."""
    _, outside = layout
    _no_research(monkeypatch)
    res = runner.invoke(cli.app, ["primers", "build", "--topic", "T", "--pages", "1", "--pdfs", "0",
                                  "--json-bundles", "1", "--engine", "outline",
                                  "--copy-to", str(outside / "copy"), "--json"])
    assert res.exit_code == 0, res.output
    assert any((outside / "copy").glob("*.json"))


def test_cli_build_out_dir_outside_is_a_clean_error(layout):
    _, outside = layout
    res = runner.invoke(cli.app, ["primers", "build", "--topic", "T", "--engine", "outline",
                                  "--pdfs", "0", "--out-dir", str(outside / "dist")])
    assert res.exit_code == 1 and "authorized" in res.output and "Traceback" not in res.output
    assert not (outside / "dist").exists()


# ── 3. MCP file tools are opt-in ──────────────────────────────────────────

def test_file_tools_not_listed_by_default():
    assert not set(mcp_server.FILE_TOOLS) & set(mcp_server.TOOLS)
    data = json.loads(runner.invoke(cli.app, ["mcp", "--json"]).stdout)
    assert data["file_tools"] is False
    assert "build_primer" not in data["tools"] and "convert_document" not in data["tools"]


def test_file_tools_opt_in_flag_env_and_config(tmp_path, monkeypatch):
    on = json.loads(runner.invoke(cli.app, ["mcp", "--allow-file-tools", "--allow-dir", str(tmp_path),
                                            "--json"]).stdout)
    assert on["file_tools"] is True and set(mcp_server.FILE_TOOLS) <= set(on["tools"])
    assert on["allowed_dirs"] == [os.path.realpath(tmp_path)]
    monkeypatch.setenv("KX_MCP_FILE_TOOLS", "1")
    assert json.loads(runner.invoke(cli.app, ["mcp", "--json"]).stdout)["file_tools"] is True
    monkeypatch.delenv("KX_MCP_FILE_TOOLS")
    assert runner.invoke(cli.app, ["config", "set", "mcp_file_tools", "on"]).exit_code == 0
    assert json.loads(runner.invoke(cli.app, ["mcp", "--json"]).stdout)["file_tools"] is True


def test_allow_dir_without_opt_in_is_usage_error(tmp_path):
    res = runner.invoke(cli.app, ["mcp", "serve", "--allow-dir", str(tmp_path)])
    assert res.exit_code == 2


def test_config_snippet_carries_the_opt_in(tmp_path):
    snip = mcp_server.config_snippet("claude-desktop", "kx", allow_file_tools=True,
                                     allow_dirs=[str(tmp_path)])
    args = json.loads(snip["snippet"])["mcpServers"]["kinetixai"]["args"]
    assert args == ["mcp", "serve", "--allow-file-tools", "--allow-dir", str(tmp_path)]
    plain = json.loads(mcp_server.config_snippet("claude-desktop", "kx")["snippet"])
    assert plain["mcpServers"]["kinetixai"]["args"] == ["mcp", "serve"]


def test_mcp_tool_bounds():
    with pytest.raises(mcp_server.ToolInputError):
        mcp_server._bounded(1000, "pages", 1, mcp_server.MAX_PAGES)
    with pytest.raises(mcp_server.ToolInputError):
        mcp_server._bounded(-1, "images", 0, mcp_server.MAX_IMAGES)
    assert mcp_server._bounded("8", "pages", 1, 42) == 8


# MCP over a real stdio session with the official SDK client (1.x and 2.x).

DEAD_PROXY = "http://127.0.0.1:9"


def _env(tmp_path):
    env = dict(os.environ, KX_CONFIG_DIR=str(tmp_path / "c"), KX_DATA_DIR=str(tmp_path / "d"),
               KX_NO_KEYRING="1", HTTPS_PROXY=DEAD_PROXY, HTTP_PROXY=DEAD_PROXY, ALL_PROXY=DEAD_PROXY,
               https_proxy=DEAD_PROXY, http_proxy=DEAD_PROXY, all_proxy=DEAD_PROXY, NO_PROXY="",
               no_proxy="", OLLAMA_HOST="http://127.0.0.1:9")
    for var in ("GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN", "KX_TOKEN", "KX_ALLOWED_DIRS",
                "KX_MCP_FILE_TOOLS", "KX_OUTPUT_DIR"):
        env.pop(var, None)
    return env


def _session(tmp_path, args, calls, cwd=None):
    pytest.importorskip("mcp")
    import asyncio

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go(errlog):
        params = StdioServerParameters(command=sys.executable, args=["-m", "kinetixai", "mcp", *args],
                                       env=_env(tmp_path), cwd=str(cwd) if cwd else None)
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                out = {}
                for key, (name, a) in calls.items():
                    try:
                        out[key] = await s.call_tool(name, a)
                    except Exception as exc:  # noqa: BLE001
                        out[key] = exc
                return names, out

    with open(tmp_path / "server.log", "w") as errlog:
        return asyncio.run(asyncio.wait_for(go(errlog), 120))


def _err(res) -> bool:
    return bool(getattr(res, "is_error", None) or getattr(res, "isError", None))


def _json(res) -> dict:
    return json.loads(res.content[0].text)


def test_mcp_session_file_tools_absent_by_default(tmp_path):
    names, out = _session(tmp_path, [], {
        "call": ("convert_document", {"source": "/etc/passwd"})})
    assert names == set(mcp_server.TOOLS)
    assert "build_primer" not in names and "convert_document" not in names
    # Calling an unlisted tool is refused (protocol error or tool error), and reads nothing.
    res = out["call"]
    assert isinstance(res, Exception) or _err(res)
    assert "root:" not in str(getattr(res, "content", res))


def test_mcp_session_file_tools_confined(tmp_path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    (allowed / "notes.md").write_text("# Notes\nTiling keeps data in SRAM.", encoding="utf-8")
    (outside / "secret.md").write_text("TOP SECRET", encoding="utf-8")
    base = {"engine": "outline", "pages": 1, "pdfs": 0, "json_bundles": 1}
    names, out = _session(tmp_path, ["--allow-file-tools", "--allow-dir", str(allowed)], {
        "ok": ("convert_document", {"source": "notes.md", **base}),
        "dotdot": ("convert_document", {"source": "../outside/secret.md", **base}),
        "abs": ("convert_document", {"source": str(outside / "secret.md"), **base}),
        "etc": ("convert_document", {"source": "/etc/passwd", **base}),
        "tilde": ("convert_document", {"source": "~/.ssh/id_rsa", **base}),
        "http": ("convert_document", {"source": "http://169.254.169.254/latest/meta-data/", **base}),
        "out_escape": ("build_primer", {"topic": "T", "out_dir": "../outside", **base}),
        "out_abs": ("build_primer", {"topic": "T", "out_dir": str(outside), **base}),
        "pages": ("build_primer", {"topic": "T", **{**base, "pages": 5000}}),
    }, cwd=outside)   # the server's cwd is NOT authorized
    assert set(mcp_server.FILE_TOOLS) <= names
    ok = out["ok"]
    assert not _err(ok), ok.content
    written = Path(_json(ok)["json"][0])
    assert written.resolve().is_relative_to(allowed.resolve())
    for key in ("dotdot", "abs", "etc", "tilde", "http", "out_escape", "out_abs", "pages"):
        res = out[key]
        assert _err(res), key
        payload = _json(res)
        assert payload["ok"] is False and payload["error"], key
        assert "TOP SECRET" not in json.dumps(payload) and "root:x" not in json.dumps(payload)
    assert sorted(p.name for p in outside.iterdir()) == ["secret.md"]


# ── 7. remote URLs ────────────────────────────────────────────────────────

@pytest.mark.parametrize("url", [
    "http://example.org/a.pdf", "ftp://example.org/a.pdf", "file:///etc/passwd",
    "gopher://example.org/", "https://user:pw@example.org/a.pdf", "https://localhost/a.pdf",
    "https://127.0.0.1/a.pdf", "https://10.0.0.8/a.pdf", "https://192.168.1.1/a.pdf",
    "https://172.16.0.1/a.pdf", "https://169.254.169.254/latest/meta-data/",
    "https://100.100.100.200/", "https://100.64.0.1/", "https://0.0.0.0/",
    "https://[::1]/", "https://[::ffff:127.0.0.1]/", "https://[fd00:ec2::254]/",
    "https://[fe80::1]/", "https://metadata.google.internal/", "https://printer.local/",
    "https://2130706433/",
])
def test_unsafe_urls_rejected(url):
    with pytest.raises(urlguard.UrlPolicyError):
        urlguard.check_url(url)


def test_dns_answers_are_all_checked(monkeypatch):
    monkeypatch.setattr(urlguard, "resolve", lambda h, p: ["93.184.216.34", "10.1.2.3"])
    with pytest.raises(urlguard.UrlPolicyError, match="private"):
        urlguard.check_url("https://rebind.example/a.pdf")
    monkeypatch.setattr(urlguard, "resolve", lambda h, p: ["169.254.169.254"])
    with pytest.raises(urlguard.UrlPolicyError, match="metadata"):
        urlguard.check_url("https://looks-public.example/")


def test_http_is_upgraded_never_fetched_plain():
    assert urlguard.check_url("http://arxiv.org/pdf/1", upgrade_http=True) == "https://arxiv.org/pdf/1"


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_redirect_to_private_address_blocked():
    def handler(req):
        if req.url.host == "papers.example":
            return httpx.Response(302, headers={"location": "https://169.254.169.254/latest/"})
        raise AssertionError(f"followed to {req.url}")
    with pytest.raises(urlguard.UrlPolicyError, match="metadata"):
        urlguard.fetch_to(_client(handler), "https://papers.example/a.pdf", io.BytesIO(),
                          max_bytes=1000)


def test_redirect_to_http_blocked_and_redirects_capped():
    def to_http(req):
        return httpx.Response(302, headers={"location": "http://papers.example/b"})
    # http redirects are upgraded, which loops here until the cap.
    with pytest.raises(urlguard.UrlPolicyError, match="redirects"):
        urlguard.fetch_to(_client(to_http), "https://papers.example/a", io.BytesIO(),
                          max_bytes=1000, max_redirects=3)
    with pytest.raises(urlguard.UrlPolicyError, match="only https"):
        urlguard.fetch_to(_client(to_http), "https://papers.example/a", io.BytesIO(),
                          max_bytes=1000, upgrade_http=False)


def test_content_type_allowlist_and_magic():
    html = _client(lambda r: httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>"))
    with pytest.raises(urlguard.UrlPolicyError, match="content type"):
        urlguard.fetch_to(html, "https://p.example/a.pdf", io.BytesIO(), max_bytes=1000,
                          content_types=cli.PDF_TYPES, magic=b"%PDF-")
    untyped = _client(lambda r: httpx.Response(200, content=b"not a pdf at all"))
    with pytest.raises(urlguard.UrlPolicyError, match="file type"):
        urlguard.fetch_to(untyped, "https://p.example/a.pdf", io.BytesIO(), max_bytes=1000,
                          content_types=cli.PDF_TYPES, magic=b"%PDF-")


def test_download_size_cap():
    big = _client(lambda r: httpx.Response(200, headers={"content-type": "application/pdf"},
                                           content=b"%PDF-" + b"x" * 5000))
    with pytest.raises(urlguard.UrlPolicyError, match="limit"):
        urlguard.fetch_to(big, "https://p.example/a.pdf", io.BytesIO(), max_bytes=100)
    declared = _client(lambda r: httpx.Response(
        200, headers={"content-type": "application/pdf", "content-length": "999999"}, content=b"%PDF-"))
    with pytest.raises(urlguard.UrlPolicyError, match="limit"):
        urlguard.fetch_to(declared, "https://p.example/a.pdf", io.BytesIO(), max_bytes=100)


def test_pdf_download_refuses_metadata_link(tmp_path):
    """A pdf_url from third-party metadata pointing at the metadata service."""
    def handler(req):
        raise AssertionError(f"fetched {req.url}")
    paper = Paper(title="t", arxiv_id="1234.5678", pdf_url="http://169.254.169.254/latest/meta-data/")
    with pytest.raises(cli.net.SourceError, match="metadata"):
        cli._download(paper, tmp_path, _client(handler))
    assert list(tmp_path.iterdir()) == []


def test_ingest_url_rules():
    for bad in ("http://github.com/a/b", "https://evil.example/github.com/a/b",
                "https://169.254.169.254/latest", "file:///etc/passwd"):
        with pytest.raises(ingest.IngestError):
            ingest.load(bad, "t", policy=PathPolicy.mcp())


def test_github_ingest_cannot_be_redirected_off_github():
    def handler(req):
        if req.url.host == "api.github.com":
            return httpx.Response(302, headers={"location": "https://169.254.169.254/x"})
        raise AssertionError(f"followed to {req.url}")
    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    with pytest.raises(ingest.IngestError, match="only https to"):
        ingest.load("https://github.com/a/b", "t", client=client, policy=PathPolicy.mcp())


# ── 8. size and resource limits ───────────────────────────────────────────

def test_input_size_limit(layout, monkeypatch):
    allowed, _ = layout
    monkeypatch.setenv("KX_MAX_INPUT_BYTES", "10")
    with pytest.raises(LimitError, match="KX_MAX_INPUT_BYTES"):
        PathPolicy.cli().read_input("notes.md")
    with pytest.raises(ingest.IngestError, match="input limit"):
        ingest.load("notes.md", "t", policy=PathPolicy.cli())


def test_pdf_page_limit_warns(layout, monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    allowed, _ = layout
    w = pypdf.PdfWriter()
    for _ in range(3):
        w.add_blank_page(width=200, height=200)
    with open(allowed / "p.pdf", "wb") as fh:
        w.write(fh)
    monkeypatch.setenv("KX_MAX_PDF_PAGES", "2")
    mat = ingest.load("p.pdf", "t", policy=PathPolicy.cli())
    assert any("3 pages" in x and "KX_MAX_PDF_PAGES" in x for x in mat.warnings)


def test_slide_limit(layout, monkeypatch):
    pptx = pytest.importorskip("pptx")
    allowed, _ = layout
    prs = pptx.Presentation()
    for _ in range(3):
        prs.slides.add_slide(prs.slide_layouts[5])
    prs.save(allowed / "deck.pptx")
    monkeypatch.setenv("KX_MAX_SLIDES", "2")
    with pytest.raises(ingest.IngestError, match="slide limit"):
        ingest.load("deck.pptx", "t", policy=PathPolicy.cli())


def test_output_size_limit(layout, monkeypatch):
    _no_research(monkeypatch)
    monkeypatch.setenv("KX_MAX_OUTPUT_BYTES", "10")
    with pytest.raises(LimitError, match="KX_MAX_OUTPUT_BYTES"):
        b.build(BuildRequest(topic="T", pages=1, pdfs=0, jsons=1, engine="outline", out_dir="dist"))


def test_build_timeout(monkeypatch):
    ticks = [0.0, 5.0, 100.0]
    monkeypatch.setattr("time.monotonic", lambda: ticks.pop(0) if ticks else 1000.0)
    log = b._deadline_log(lambda s: None, 10)
    log("first")                                  # t=5
    with pytest.raises(b.BuildTimeout, match="KX_BUILD_TIMEOUT"):
        log("second")                             # t=100


def test_mcp_policy_has_a_build_timeout():
    assert PathPolicy.mcp().limits.build_timeout_s == safety.MCP_BUILD_TIMEOUT_S
    assert PathPolicy.cli().limits.build_timeout_s == 0


def test_renderer_never_fetches_files_or_network():
    pytest.importorskip("weasyprint")
    from kinetixai.primers.renderer import _offline_fetcher
    f = _offline_fetcher()
    fetch = getattr(f, "fetch", f)
    for url in ("file:///etc/passwd", "http://169.254.169.254/", "https://example.org/x.css"):
        with pytest.raises(ValueError):
            fetch(url)


# ── 9. no personal absolute paths in the repo ─────────────────────────────

def test_catalog_has_no_absolute_paths():
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load((REPO / "primers_catalog.yaml").read_text(encoding="utf-8"))

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                yield from walk(x)
        elif isinstance(v, list):
            for x in v:
                yield from walk(x)
        elif isinstance(v, str):
            yield v
    for s in walk(data):
        assert not s.startswith(("/", "~")) and not safety._DRIVE.match(s), s


def test_no_personal_home_paths_in_tracked_files():
    try:
        files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True,
                               check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout (sdist): nothing to scan")
    needles = ["/" + "Users" + "/", "/" + "home" + "/"]
    hits = []
    for name in files:
        path = REPO / name
        if path.suffix in (".png", ".pdf", ".pptx", ".ico") or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits += [f"{name}: {n}" for n in needles if n in text]
    assert hits == []
