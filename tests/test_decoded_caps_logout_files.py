"""Decoded-size caps, total deadlines, logout accounting, safe temp files and
control-character stripping."""
from __future__ import annotations

import gzip
import json
import os
import zlib

import httpx
import pytest
from typer.testing import CliRunner

from kinetixai import auth, cli, config, net
from kinetixai.api import ApiError, KinetixApi
from kinetixai.models import Paper

from conftest import REAL_NET_CLIENT

runner = CliRunner()
POSIX = os.name == "posix"
EP = "https://kinetixai.ai"
BOMB_PLAIN = 8 * 1024 * 1024  # decodes to 8 MiB ...
BOMB = gzip.compress(b"\0" * BOMB_PLAIN, 9)  # ... from a few KiB on the wire


def _gz(handler_body=BOMB, encoding="gzip", status=200):
    return lambda r: httpx.Response(status, content=handler_body, headers={"Content-Encoding": encoding})


def test_the_bomb_is_small_on_the_wire():
    assert len(BOMB) < 64 * 1024


# --- F1: decoded bytes are capped on every read path ---------------------------------------

def test_gzip_bomb_is_stopped_by_decoded_size_on_get():
    with net.cap(httpx.Client(transport=httpx.MockTransport(_gz())), 1024 * 1024) as c:
        with pytest.raises(net.ResponseTooLarge):
            c.get("https://x.example/")


def test_a_gzip_bomb_never_expands_past_the_cap_in_memory():
    """zlib's max_length bounds each step: memory stays near the cap, not the bomb's size."""
    import tracemalloc
    bomb = gzip.compress(b"\0" * (64 * 1024 * 1024), 9)  # 64 MiB decoded, one small chunk
    class Raw(httpx.BaseTransport):  # Response(content=...) decodes when built; a real transport streams
        def handle_request(self, request):
            return httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=httpx.ByteStream(bomb))
    with net.cap(httpx.Client(transport=Raw()), 1024 * 1024) as c:
        tracemalloc.start()
        try:
            with pytest.raises(net.ResponseTooLarge):
                c.get("https://x.example/")
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak < 16 * 1024 * 1024, peak


def test_deflate_bomb_is_stopped_too():
    body = zlib.compress(b"\0" * BOMB_PLAIN, 9)
    with net.cap(httpx.Client(transport=httpx.MockTransport(_gz(body, "deflate"))), 1024 * 1024) as c:
        with pytest.raises(net.ResponseTooLarge):
            c.get("https://x.example/")


def test_gzip_bomb_is_stopped_on_streamed_reads():
    with net.cap(httpx.Client(transport=httpx.MockTransport(_gz())), 1024 * 1024) as c:
        with pytest.raises(net.ResponseTooLarge), c.stream("GET", "https://x.example/") as r:
            for _ in r.iter_bytes():
                pass


def test_decoded_cap_is_exact():
    """At the cap passes; one byte over fails (decoded size, not wire size)."""
    cap = 100_000
    ok = gzip.compress(b"a" * cap)
    over = gzip.compress(b"a" * (cap + 1))
    with net.cap(httpx.Client(transport=httpx.MockTransport(_gz(ok))), cap) as c:
        assert len(c.get("https://x.example/").content) == cap
    with net.cap(httpx.Client(transport=httpx.MockTransport(_gz(over))), cap) as c, \
            pytest.raises(net.ResponseTooLarge):
        c.get("https://x.example/")


def test_plain_and_compressed_answers_still_decode():
    payload = json.dumps({"k": "v" * 1000}).encode()
    for body, enc in ((payload, None), (gzip.compress(payload), "gzip"), (zlib.compress(payload), "deflate"),
                      (zlib.compress(payload)[2:-4], "deflate")):  # raw deflate, as some servers send
        headers = {"Content-Encoding": enc} if enc else {}
        t = httpx.MockTransport(lambda r, b=body, h=headers: httpx.Response(200, content=b, headers=h))
        with net.cap(httpx.Client(transport=t), 1024 * 1024) as c:
            r = c.get("https://x.example/")
            assert r.json() == {"k": "v" * 1000}, enc
            assert "content-encoding" not in r.headers  # httpx must not decode a second time


def test_only_gzip_and_deflate_are_asked_for_and_others_are_refused():
    seen = []

    def h(r):
        seen.append(r.headers.get("accept-encoding"))
        return httpx.Response(200, content=b"x", headers={"Content-Encoding": "br"})
    # the client asks for br; the transport must replace that with what it can decode
    with net.cap(httpx.Client(transport=httpx.MockTransport(h), headers={"Accept-Encoding": "br, zstd"}), 1024) as c:
        with pytest.raises(net.EncodingRefused):
            c.get("https://x.example/")
        with pytest.raises(net.SourceError, match="will not decode"):
            net.request(c, "GET", "https://x.example/", source="Test", retries=0)
    assert seen and all(s == "gzip, deflate" for s in seen)


def test_a_gzip_bomb_from_the_kinetixai_api_is_an_error(mock_http, monkeypatch):
    monkeypatch.setattr(cli, "API_MAX_BYTES", 64 * 1024)
    monkeypatch.setenv("KX_TOKEN", "kx_" + "b" * 40)
    mock_http(_gz(gzip.compress(json.dumps({"user": {"email": "x" * BOMB_PLAIN}}).encode())))
    res = runner.invoke(cli.app, ["whoami"])
    assert res.exit_code != 0 and "Traceback" not in res.output
    with net.cap(httpx.Client(transport=httpx.MockTransport(_gz())), 64 * 1024) as c, pytest.raises(ApiError):
        KinetixApi(EP, c, "kx_" + "b" * 40).me()


def test_a_gzip_bomb_fails_the_doctor_probe_without_hanging(mock_http, monkeypatch):
    from kinetixai import doctor
    monkeypatch.setattr(doctor, "PROBE_MAX_BYTES", 64 * 1024)
    mock_http(_gz())
    net_checks = doctor.run()["network"]
    assert net_checks and all(c["ok"] is False and c["error"] == "ResponseTooLarge" for c in net_checks)


def test_a_gzip_bomb_pdf_is_not_saved_and_leaves_no_part_file(tmp_path):
    out = tmp_path / "pdfs"
    paper = Paper(title="t", arxiv_id="2401.00001", pdf_url="https://arxiv.org/pdf/2401.00001")
    with net.cap(httpx.Client(transport=httpx.MockTransport(_gz())), 1024 * 1024) as c:
        with pytest.raises(net.SourceError, match="stopped"):
            cli._download(paper, out, c)
    assert list(out.iterdir()) == []


def test_real_net_client_wraps_every_transport(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    with REAL_NET_CLIENT(max_bytes=1234, deadline=5.0) as c:
        assert isinstance(c._transport, net.CappedTransport) and c._transport.max_bytes == 1234
        mounts = [m for m in c._mounts.values() if m is not None]
        assert mounts and all(isinstance(m, net.CappedTransport) and m.max_bytes == 1234 for m in mounts)
    with REAL_NET_CLIENT(direct=True) as c:  # loopback: no proxy mounts at all, still capped
        assert isinstance(c._transport, net.CappedTransport) and c._transport.max_bytes == net.MAX_BYTES
        assert not [m for m in c._mounts.values() if m is not None]


def test_real_net_client_stops_a_bomb_from_a_real_socket():
    """End to end through httpx's own HTTP transport, not a MockTransport."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(BOMB)))
            self.end_headers()
            self.wfile.write(BOMB)

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with REAL_NET_CLIENT(direct=True, max_bytes=1024 * 1024) as c, pytest.raises(net.ResponseTooLarge):
            c.get(f"http://127.0.0.1:{srv.server_port}/")
    finally:
        srv.shutdown()
        srv.server_close()


# --- F2: total deadline --------------------------------------------------------------------

def test_deadline_is_checked_after_headers_even_with_an_empty_body(monkeypatch):
    import time

    def slow_headers(r):
        time.sleep(0.15)
        return httpx.Response(200, content=iter(()))  # a body with no chunks at all
    with net.cap(httpx.Client(transport=httpx.MockTransport(slow_headers)), 1024, deadline=0.05) as c:
        with pytest.raises(net.DeadlineExceeded):
            c.get("https://x.example/")


def test_a_total_deadline_is_not_retried():
    import time
    calls = []

    def slow(r):
        calls.append(1)
        time.sleep(0.1)
        return httpx.Response(200, content=b"x")
    with net.cap(httpx.Client(transport=httpx.MockTransport(slow)), 1024, deadline=0.02) as c:
        with pytest.raises(net.SourceError, match="took too long in total"):
            net.request(c, "GET", "https://x.example/", source="Test", retries=3)
    assert len(calls) == 1


def test_embedding_clients_have_a_total_deadline(monkeypatch):
    from kinetixai.rag import index, ollama
    asked = []
    real = ollama.client

    def spy(url, timeout, deadline=None):
        asked.append(deadline)
        return real(url, timeout, deadline=deadline)
    monkeypatch.setattr(ollama, "client", spy)
    monkeypatch.setattr(ollama, "models", lambda url, client=None, why=None: ["m"])
    monkeypatch.setattr(ollama, "embed", lambda url, model, texts, c: [[1.0, 0.0] for _ in texts])
    vec = index._pack([1.0, 0.0])
    idx = {"docs": [{"key": "k", "title": "t"}], "embed_model": "m", "paths": [],
           "chunks": [{"doc": 0, "text": "attention", "v": vec, "h": index._hash("attention")}]}
    index.retrieve("attention", idx=idx, cfg={"ollama_url": "http://localhost:11434"})
    assert asked == [index.QUERY_EMBED_DEADLINE]
    assert 0 < index.QUERY_EMBED_DEADLINE <= 120 and 0 < index.EMBED_BATCH_DEADLINE <= 1800


def test_document_embedding_batches_have_a_total_deadline(monkeypatch, tmp_path):
    from kinetixai.rag import index, ollama
    asked = []
    real = ollama.client

    def spy(url, timeout, deadline=None):
        asked.append(deadline)
        return real(url, timeout, deadline=deadline)
    monkeypatch.setattr(ollama, "client", spy)
    monkeypatch.setattr(ollama, "models", lambda url, client=None, why=None: ["nomic-embed-text", "m"])
    monkeypatch.setattr(ollama, "embed", lambda url, model, texts, c: [[1.0, 0.0] for _ in texts])
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("attention is all you need " * 20)
    index.build([str(notes)], embeddings=True)
    assert asked and set(asked) == {index.EMBED_BATCH_DEADLINE}


# --- F4: logout says exactly what happened ---------------------------------------------------

class _KR:
    priority = 1

    def __init__(self, read_error=False, delete_error=False):
        self.store, self.read_error, self.delete_error = {}, read_error, delete_error

    def set_password(self, s, k, v):
        self.store[(s, k)] = v

    def get_password(self, s, k):
        if self.read_error:
            raise RuntimeError("locked")
        return self.store.get((s, k))

    def delete_password(self, s, k):
        if self.delete_error:
            raise RuntimeError("denied")
        self.store.pop((s, k), None)


def _keyring_with(monkeypatch, kr):
    monkeypatch.delenv("KX_NO_KEYRING", raising=False)
    monkeypatch.setattr(auth, "_keyring", lambda any_store=False: kr)


def test_logout_with_a_different_kx_token_keeps_the_stored_one_and_exits_1(mock_http, monkeypatch):
    seen = mock_http(lambda r: httpx.Response(200, json={"ok": True}))
    kr = _KR()
    _keyring_with(monkeypatch, kr)
    stored = "kx_" + "s" * 40
    kr.set_password(auth.SERVICE, EP, stored)
    monkeypatch.setenv("KX_TOKEN", "kx_" + "e" * 40)
    res = runner.invoke(cli.app, ["logout", "--json"])
    out = json.loads(res.stdout)
    assert res.exit_code == 1 and out["ok"] is False
    assert out["revoked"] is True and out["removed"] is False
    assert kr.store == {(auth.SERVICE, EP): stored}           # the other token is not deleted
    assert len(seen) == 1 and seen[0].headers["authorization"] == "Bearer " + "kx_" + "e" * 40
    assert any("different token is stored" in p for p in out["problems"])
    assert any("KX_TOKEN" in n for n in out["notes"])


def test_logout_with_the_same_kx_token_removes_it(mock_http, monkeypatch):
    mock_http(lambda r: httpx.Response(200, json={"ok": True}))
    kr = _KR()
    _keyring_with(monkeypatch, kr)
    tok = "kx_" + "s" * 40
    kr.set_password(auth.SERVICE, EP, tok)
    monkeypatch.setenv("KX_TOKEN", tok)
    res = runner.invoke(cli.app, ["logout", "--json"])
    out = json.loads(res.stdout)
    assert res.exit_code == 0 and out["revoked"] and out["removed"] and kr.store == {}


def test_logout_keyring_read_error_is_not_not_logged_in(mock_http, monkeypatch):
    seen = mock_http(lambda r: httpx.Response(200, json={"ok": True}))
    _keyring_with(monkeypatch, _KR(read_error=True))
    res = runner.invoke(cli.app, ["logout"])
    assert res.exit_code == 1 and "Not logged in" not in res.output
    assert "keyring could not be read" in res.stderr and "nothing was revoked or removed" in res.stderr
    assert seen == []


def test_logout_keyring_delete_failure_is_reported(mock_http, monkeypatch):
    seen = mock_http(lambda r: httpx.Response(200, json={"ok": True}))
    kr = _KR(delete_error=True)
    _keyring_with(monkeypatch, kr)
    kr.set_password(auth.SERVICE, EP, "kx_" + "d" * 40)
    res = runner.invoke(cli.app, ["logout", "--json"])
    out = json.loads(res.stdout)
    assert res.exit_code == 1 and out["revoked"] is True and out["removed"] is False and seen
    assert any("could not be removed" in p for p in out["problems"])
    res = runner.invoke(cli.app, ["logout"])
    assert res.exit_code == 1 and "Logged out" not in res.output


@pytest.mark.skipif(not POSIX, reason="POSIX permissions")
def test_logout_token_file_write_error_is_a_message_not_a_traceback(mock_http, monkeypatch):
    mock_http(lambda r: httpx.Response(200, json={"ok": True}))
    auth.save(EP, "kx_" + "f" * 40)
    monkeypatch.setattr(auth, "_write_file", lambda data: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    res = runner.invoke(cli.app, ["logout"])
    assert res.exit_code == 1 and (res.exception is None or isinstance(res.exception, SystemExit))
    assert "Traceback" not in res.output and "token file could not be updated" in res.stderr
    assert "Logged out" not in res.output


def test_logout_says_when_the_keyring_was_skipped(monkeypatch):
    res = runner.invoke(cli.app, ["logout", "--json"])
    out = json.loads(res.stdout)
    assert res.exit_code == 0 and any("KX_NO_KEYRING=1" in n for n in out["notes"])
    res = runner.invoke(cli.app, ["logout"])
    assert "KX_NO_KEYRING=1" in res.stderr


# --- F5: the PDF temp file ---------------------------------------------------------------------

def _pdf_client(body=b"%PDF-1.4 hello"):
    return net.cap(httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=body))))


@pytest.mark.skipif(not POSIX, reason="symlinks")
def test_download_never_writes_through_a_planted_part_link(tmp_path):
    out = tmp_path / "pdfs"
    out.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    (out / "2401.00001.part").symlink_to(victim)
    paper = Paper(title="t", arxiv_id="2401.00001", pdf_url="https://arxiv.org/pdf/2401.00001")
    with _pdf_client() as c:
        dest = cli._download(paper, out, c)
    assert victim.read_text() == "keep me"
    assert dest.read_bytes() == b"%PDF-1.4 hello" and not dest.is_symlink()
    assert sorted(p.name for p in out.iterdir()) == ["2401.00001.pdf"]


def test_download_failure_leaves_no_part_file(tmp_path):
    out = tmp_path / "pdfs"

    def broken():
        yield b"%PDF-1.4 part"
        raise httpx.ReadError("connection reset")
    paper = Paper(title="t", arxiv_id="2401.00002", pdf_url="https://arxiv.org/pdf/2401.00002")
    t = httpx.MockTransport(lambda r: httpx.Response(200, content=broken()))
    with net.cap(httpx.Client(transport=t)) as c, pytest.raises(net.SourceError, match="ReadError"):
        cli._download(paper, out, c)
    assert list(out.iterdir()) == []
    t404 = httpx.MockTransport(lambda r: httpx.Response(404))
    with net.cap(httpx.Client(transport=t404)) as c:  # an HTTP error leaves nothing either
        with pytest.raises(net.SourceError, match="404"):
            cli._download(paper, out, c)
    assert list(out.iterdir()) == []


# --- F6: client config files ---------------------------------------------------------------

@pytest.mark.skipif(not (POSIX and hasattr(os, "mkfifo")), reason="FIFOs")
def test_mcp_write_refuses_a_fifo_without_blocking(tmp_path):
    from kinetixai import mcp_server
    fifo = tmp_path / "claude_desktop_config.json"
    os.mkfifo(fifo)
    import threading
    result = {}

    def go():
        try:
            mcp_server._read_bounded(fifo)
        except mcp_server.ConfigWriteError as exc:
            result["err"] = str(exc)
    th = threading.Thread(target=go, daemon=True)
    th.start()
    th.join(3)
    if th.is_alive():  # unblock the reader so the test process can end
        with open(fifo, "wb"):
            pass
        pytest.fail("reading a FIFO blocked")
    assert "not a regular file" in result.get("err", "")


@pytest.mark.skipif(not POSIX, reason="POSIX modes")
def test_mcp_write_keeps_the_files_own_mode_read_through_its_handle(tmp_path, monkeypatch):
    from kinetixai import mcp_server
    cfg = tmp_path / "claude_desktop_config.json"
    cfg.write_text('{"mcpServers": {"other": {"command": "x"}}}')
    cfg.chmod(0o640)
    text, mode = mcp_server._read_bounded(cfg)
    assert mode == 0o640 and "other" in text
    monkeypatch.setattr(mcp_server.shutil, "copymode", lambda *a, **k: pytest.fail("copymode follows links"))
    res = mcp_server.write_config("claude-desktop", cfg)
    assert res["changed"] and (cfg.stat().st_mode & 0o777) == 0o640


# --- N7: C1 controls and bidi overrides ----------------------------------------------------

@pytest.mark.parametrize("ch", ["\x85", "\x9b", "\x9d", "\u202e", "\u2066", "\u200f", "\x7f"])
def test_describe_and_warnings_strip_c1_and_bidi(ch, capsys):
    out = config.describe(f"https://h.example/a{ch}b")
    assert ch not in out
    config._warn(f"bad value a{ch}b")
    assert ch not in capsys.readouterr().err
