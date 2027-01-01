"""kx mcp --config <client> --write: adds kinetixai, keeps everything else."""
import json
import os
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from kinetixai import cli, mcp_server

runner = CliRunner()


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: h))
    monkeypatch.setattr(mcp_server, "command_path", lambda: "/opt/kx/bin/kx")
    return h


def test_antigravity_snippet_matches_documented_shape():
    snip = mcp_server.config_snippet("antigravity", "kx")
    assert snip["file"] == "~/.gemini/config/mcp_config.json"
    assert ".agents/mcp_config.json" in snip["note"]
    assert json.loads(snip["snippet"]) == {"mcpServers": {"kinetixai": {"command": "kx", "args": ["mcp"]}}}


def test_print_only_never_writes(home):
    res = runner.invoke(cli.app, ["mcp", "--config", "antigravity"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["mcpServers"]["kinetixai"]["args"] == ["mcp"]
    assert not (home / ".gemini").exists()


def test_write_creates_global_antigravity_config(home):
    res = runner.invoke(cli.app, ["mcp", "--config", "antigravity", "--write", "--json"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout)
    path = home / ".gemini" / "config" / "mcp_config.json"
    assert out["file"] == str(path) and out["created"] and out["changed"] and out["backup"] is None
    assert json.loads(path.read_text()) == {
        "mcpServers": {"kinetixai": {"command": "/opt/kx/bin/kx", "args": ["mcp"]}}}


def test_write_keeps_other_servers_and_keys_and_backs_up(home, tmp_path):
    ws = tmp_path / "ws" / ".agents" / "mcp_config.json"
    ws.parent.mkdir(parents=True)
    before = {"mcpServers": {"sqlite": {"command": "node", "args": ["s.js"], "env": {"DB": "x"}},
                             "remote": {"serverUrl": "https://example.com/mcp"}},
              "other": True}
    ws.write_text(json.dumps(before))
    res = runner.invoke(cli.app, ["mcp", "--config", "antigravity", "--write", "--file", str(ws), "--json"])
    assert res.exit_code == 0, res.output
    after = json.loads(ws.read_text())
    assert after["other"] is True
    assert after["mcpServers"]["sqlite"] == before["mcpServers"]["sqlite"]
    assert after["mcpServers"]["remote"] == before["mcpServers"]["remote"]
    assert after["mcpServers"]["kinetixai"] == {"command": "/opt/kx/bin/kx", "args": ["mcp"]}
    assert json.loads(Path(json.loads(res.stdout)["backup"]).read_text()) == before
    assert not (home / ".gemini").exists()  # --file wins over the global default


def test_write_is_idempotent_and_keeps_user_fields(home):
    path = home / ".gemini" / "config" / "mcp_config.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"mcpServers": {"kinetixai": {
        "command": "/old/kx", "args": ["mcp"], "env": {"KX_DATA_DIR": "/d"}, "disabled": False}}}))
    first = json.loads(runner.invoke(cli.app, ["mcp", "--config", "antigravity", "--write", "--json"]).stdout)
    assert first["changed"]
    entry = json.loads(path.read_text())["mcpServers"]["kinetixai"]
    assert entry == {"command": "/opt/kx/bin/kx", "args": ["mcp"], "env": {"KX_DATA_DIR": "/d"}, "disabled": False}
    mtime = path.stat().st_mtime_ns
    second = runner.invoke(cli.app, ["mcp", "--config", "antigravity", "--write"])
    assert second.exit_code == 0 and "already set up" in second.stdout
    assert path.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", '{"mcpServers": []}'])
def test_unreadable_config_is_left_untouched(home, content):
    path = home / ".gemini" / "config" / "mcp_config.json"
    path.parent.mkdir(parents=True)
    path.write_text(content)
    res = runner.invoke(cli.app, ["mcp", "--config", "antigravity", "--write"])
    assert res.exit_code == 1
    assert "unchanged" in res.stderr and "Traceback" not in res.output
    assert path.read_text() == content
    assert not path.with_name(path.name + ".bak").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_write_keeps_file_mode(home):
    path = home / ".cursor" / "mcp.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    os.chmod(path, 0o600)
    assert runner.invoke(cli.app, ["mcp", "--config", "cursor", "--write"]).exit_code == 0
    assert (path.stat().st_mode & 0o777) == 0o600
    assert "kinetixai" in json.loads(path.read_text())["mcpServers"]


@pytest.mark.parametrize("args", [
    ["mcp", "--write"],
    ["mcp", "--file", "x.json"],
    ["mcp", "--config", "antigravity", "--file", "x.json"],
    ["mcp", "--config", "goose", "--write"],          # YAML: paste only
    ["mcp", "--config", "cline", "--write"],          # no standard path without --file
    ["mcp", "--config", "nope", "--write"],
])
def test_write_usage_errors(home, args):
    res = runner.invoke(cli.app, args)
    assert res.exit_code == 2, res.output
    assert "Traceback" not in res.output
    assert not (home / ".gemini").exists()


@pytest.fixture(autouse=True)
def _no_carried_env(monkeypatch):
    # These tests pin the exact config shape; carrying the test's own KX_DATA_DIR is tested elsewhere.
    from kinetixai import mcp_server
    monkeypatch.setattr(mcp_server, "carried_env", lambda: {})
