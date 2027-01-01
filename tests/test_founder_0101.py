"""Fixes from the founder's MacBook test of 0.3.0 (1 Jan 2027).

- Feed caches were written with the umask's mode, so the next read "made X private" with a warning.
- Deadlines printed the UTC moment with the venue's zone label (ACL 23:59 AoE showed as 11:59 AoE a day late).
- `kx rag ask --model default` looked for a model named "default".
- `kx rag ask` about a paper not in the library showed unrelated passages with no warning.
"""
from __future__ import annotations

import os
import stat

import pytest

from kinetixai import feeds, output
from kinetixai.rag import index as rag


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_feed_caches_are_written_private(monkeypatch, capsys):
    old = os.umask(0o022)
    try:
        feeds._write_cache("venues", "https://kinetixai.ai", '{"data": []}', None)
        feeds._touch("venues", "https://kinetixai.ai", {"etag": None})
    finally:
        os.umask(old)
    body, meta = feeds._paths("venues", "https://kinetixai.ai")
    assert stat.S_IMODE(body.stat().st_mode) == 0o600 and stat.S_IMODE(meta.stat().st_mode) == 0o600
    feeds._read_cache("venues", "https://kinetixai.ai") if hasattr(feeds, "_read_cache") else None
    assert "made" not in capsys.readouterr().err


@pytest.mark.parametrize("n, want", [
    ({"submission_at": "2027-01-05T11:59:59+00:00", "timezone": "AoE"}, "2027-01-04 23:59 AoE (2027-01-05 11:59 UTC)"),
    ({"submission_at": "2027-03-02T07:59:59+00:00", "timezone": "America/Los_Angeles"},
     "2027-03-01 23:59 America/Los_Angeles (2027-03-02 07:59 UTC)"),
    ({"submission_at": "2027-05-06T23:59:59+00:00", "timezone": "UTC"}, "2027-05-06 23:59 UTC"),
    ({"submission": "2027-05-06", "timezone": "AoE"}, "2027-05-06 AoE"),
    ({"submission_at": "2027-05-06T23:59:59+00:00", "timezone": "Mars/Olympus"}, "2027-05-06 23:59 UTC"),
])
def test_deadlines_are_shown_in_their_own_zone_and_utc(n, want):
    assert output.deadline_text(n) == want


def test_missing_key_terms_are_named():
    assert rag._missing_terms("whats TriShieldRAG??", [{"text": "retrieval augmented generation", "title": "RAG"}]) == ["TriShieldRAG"]
    assert rag._missing_terms("explain BERT pretraining", [{"text": "bert uses masked pretraining", "title": ""}]) == []
    assert rag._missing_terms("what is attention", [{"text": "x", "title": ""}]) == []


def test_model_default_means_the_configured_model(monkeypatch):
    from kinetixai.rag import ollama
    monkeypatch.setattr(rag, "retrieve", lambda *a, **k: ([{"n": 1, "text": "lora adapts", "title": "LoRA"}], "keyword"))
    monkeypatch.setattr(ollama, "models", lambda url, why=None: ["llama3.2:latest"])
    seen = {}
    monkeypatch.setattr(ollama, "resolve_model", lambda installed, m: seen.setdefault("m", m) and None)
    rag.ask("lora", model="default")
    assert seen["m"] != "default"


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_new_parent_folders_are_private_too(tmp_path):
    from kinetixai import config
    old = os.umask(0o022)
    try:
        config.write_text_atomic(tmp_path / "a" / "b" / "c.json", "{}", private=True)
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "a").stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "a" / "b").stat().st_mode) == 0o700


def test_installed_model_tag_is_used():
    from kinetixai.rag import ollama
    assert ollama.resolve_model(["llama3.1:8b", "nomic-embed-text:latest"], "llama3.1") == "llama3.1:8b"
    assert ollama.resolve_model(["llama3.1:latest"], "llama3.1") == "llama3.1:latest"
    assert ollama.resolve_model(["llama3.1:8b", "llama3.1:70b"], "llama3.1") is None
    assert ollama.resolve_model(["nomic-embed-text:latest"], "llama3.1") is None


def test_focus_keeps_the_named_paper():
    ps = [{"n": 1, "key": "arxiv:2607.23838", "title": "TriShieldRAG: 3 Rings", "text": "we propose"},
          {"n": 2, "key": "arxiv:1810.04805", "title": "BERT", "text": "E[CLS] Tok 1"},
          {"n": 3, "key": "notes:arxiv:1706.03762", "title": "Your notes", "text": "testing"},
          {"n": 4, "key": "arxiv:2607.23838", "title": "TriShieldRAG: 3 Rings", "text": "ingest guard"}]
    kept = rag._focus("whats TriShieldRAG??", ps)
    assert [p["key"] for p in kept] == ["arxiv:2607.23838", "arxiv:2607.23838"] and [p["n"] for p in kept] == [1, 2]
    assert rag._focus("what is attention", ps) == ps


def test_no_match_names_the_missing_term(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda *a, **k: ([], "keyword"))
    res = rag.ask("whats TriShieldRAG??", llm=False)
    assert "TriShieldRAG" in res["note"] and "kx library add" in res["note"]


def test_ollama_cloud_models_are_not_local():
    from kinetixai.rag import ollama
    assert ollama.is_cloud_model("nemotron-3-super:cloud") and ollama.is_cloud_model("gemma4:31b-cloud")
    assert not ollama.is_cloud_model("llama3.1:8b") and not ollama.is_cloud_model("nomic-embed-text:latest")


def test_cloud_answer_model_needs_permission(monkeypatch):
    from kinetixai.rag import ollama
    monkeypatch.setattr(rag, "retrieve", lambda *a, **k: ([{"n": 1, "text": "lora", "title": "LoRA", "key": "a"}], "keyword"))
    monkeypatch.setattr(ollama, "models", lambda url, why=None: ["gemma4:31b-cloud"])
    monkeypatch.setattr(ollama, "chat", lambda *a, **k: (_ for _ in ()).throw(AssertionError("sent to the cloud")))
    res = rag.ask("lora", model="gemma4:31b-cloud")
    assert res["answer"] is None and "cloud" in res["note"] and res["local"] is True


def test_client_configs_carry_the_data_folder_and_site(monkeypatch, tmp_path):
    import json
    from kinetixai import mcp_server
    monkeypatch.setenv("KX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KINETIXAI_ENDPOINT", "https://staging.kinetixai.ai")
    monkeypatch.setenv("KX_TOKEN", "kx_secret_value")
    snip = json.loads(mcp_server.config_snippet("claude-desktop", cmd="/bin/kx")["snippet"])
    env = snip["mcpServers"]["kinetixai"]["env"]
    assert env["KX_DATA_DIR"] == str((tmp_path / "data").resolve()) and env["KINETIXAI_ENDPOINT"].startswith("https://staging")
    assert "KX_TOKEN" not in env
    cc = mcp_server.config_snippet("claude-code", cmd="/bin/kx")["snippet"]
    assert cc.startswith("claude mcp add --env ") and " --transport stdio --scope user kinetixai -- /bin/kx mcp" in cc
    assert "kx_secret_value" not in cc
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"mcpServers": {"kinetixai": {"command": "x", "env": {"MINE": "1"}}}}))
    mcp_server.write_config("cursor", f, cmd="/bin/kx")
    got = json.loads(f.read_text())["mcpServers"]["kinetixai"]["env"]
    assert got["MINE"] == "1" and "KX_DATA_DIR" in got
