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


# --- rc4 black-box round: socket-level deadline, '@' after the host, vectors, rag status ---------

import socket
import threading
import time


def _drip_server(mode):
    """A loopback server that sends one small piece every 0.2 s, for ever."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(8)
    conns = []

    def handle(c):
        try:
            c.recv(65536)
            first = {"headers": b"HTTP/1.1 200 OK\r\n", "connect": b"HTTP/1.1 200 Connection established\r\n",
                     "body": b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\n",
                     "stall": b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\nabc"}[mode]
            c.sendall(first)
            if mode == "stall":  # then nothing at all: only a bounded read can end it
                time.sleep(30)
                return
            for i in range(300):
                time.sleep(0.2)
                c.sendall(b"a" if mode == "body" else b"X-A%d: b\r\n" % i)
        except OSError:
            pass
        finally:
            c.close()

    def loop():
        while True:
            try:
                c, _ = s.accept()
            except OSError:
                return
            conns.append(c)
            threading.Thread(target=handle, args=(c,), daemon=True).start()
    threading.Thread(target=loop, daemon=True).start()
    return s, s.getsockname()[1], conns


@pytest.mark.parametrize("mode", ["headers", "body"])
def test_dribbled_headers_or_body_cannot_outlast_the_deadline(mode):
    s, port, _ = _drip_server(mode)
    try:
        t0 = time.monotonic()
        with REAL_NET_CLIENT(direct=True, deadline=1.0) as c, pytest.raises(net.DeadlineExceeded):
            c.get(f"http://127.0.0.1:{port}/")
        assert time.monotonic() - t0 < 3.0
    finally:
        s.close()


def test_a_stalled_body_ends_at_the_deadline_not_the_read_timeout():
    s, port, _ = _drip_server("stall")
    try:
        t0 = time.monotonic()
        with REAL_NET_CLIENT(direct=True, timeout=20.0, deadline=1.0) as c, pytest.raises(net.DeadlineExceeded):
            with c.stream("GET", f"http://127.0.0.1:{port}/") as r:
                for _ in r.iter_bytes():
                    pass
        assert time.monotonic() - t0 < 3.0
    finally:
        s.close()


def test_a_proxy_dribbling_its_connect_reply_cannot_outlast_the_deadline(monkeypatch):
    s, port, conns = _drip_server("connect")
    monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{port}")
    try:
        t0 = time.monotonic()
        with REAL_NET_CLIENT(deadline=1.0) as c, pytest.raises(net.SourceError, match="took too long in total"):
            net.request(c, "GET", "https://kx-test.invalid/", source="Test", retries=3)
        assert time.monotonic() - t0 < 3.0 and len(conns) == 1  # not retried
    finally:
        s.close()


def test_whoami_and_doctor_stop_at_their_deadlines_on_dribbled_headers(monkeypatch):
    from kinetixai import doctor
    s, port, _ = _drip_server("headers")
    monkeypatch.setattr(net, "client", REAL_NET_CLIENT)
    monkeypatch.setattr(cli, "API_DEADLINE", 1.0)
    monkeypatch.setattr(doctor, "PROBE_DEADLINE", 1.0)
    monkeypatch.setattr(doctor, "PROBES", [("KinetixAI", None)])
    monkeypatch.setenv("KINETIXAI_ENDPOINT", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("KX_TOKEN", "kx_" + "w" * 40)
    try:
        t0 = time.monotonic()
        res = runner.invoke(cli.app, ["whoami", "--json"])
        assert res.exit_code != 0 and time.monotonic() - t0 < 4.0
        assert "too long in total" in res.output
        t0 = time.monotonic()
        checks = doctor.run()["network"]
        assert time.monotonic() - t0 < 4.0
        assert checks[0]["ok"] is False and checks[0]["error"] == "DeadlineExceeded"
    finally:
        s.close()


@pytest.mark.parametrize("value", ["https://u:1234/D4CANARY@127.0.0.1:9", "https://AbC/D4CANARY@127.0.0.1:9",
                                   "http://localhost:8080/a@b"])
def test_an_at_after_the_host_is_refused_before_any_connection(value, mock_http, monkeypatch):
    from kinetixai import urls
    assert urls.problem(value) and urls.problem(value, userinfo=True)
    assert urls.host(value) is None and not urls.is_loopback(value)
    seen = mock_http(lambda r: httpx.Response(200, json={"user": None}))
    monkeypatch.setenv("KINETIXAI_ENDPOINT", value)
    monkeypatch.setenv("KX_TOKEN", "kx_" + "z" * 40)
    outputs = []
    for args in (["whoami"], ["whoami", "--json"], ["ask", "q"], ["logout"], ["doctor", "--json"]):
        res = runner.invoke(cli.app, args)
        outputs.append(res.output)
        assert "D4CANARY" not in res.output, args
        assert not [r for r in seen if r.url.host != "127.0.0.1" and "arxiv" not in str(r.url)
                    and r.url.host not in ("api.semanticscholar.org", "api.openalex.org", "huggingface.co",
                                           "api.github.com", "export.arxiv.org", "api.crossref.org")], args
        assert not [r for r in seen if r.url.host in ("u", "abc", "localhost", "127.0.0.1")], args
    assert "after the host" in outputs[0]


def _vec(values):
    import base64
    from array import array
    return base64.b64encode(array("f", values).tobytes()).decode()


def _write_index(chunks):
    from kinetixai.rag import index
    p = index.index_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"docs": [{"key": "k", "title": "t"}], "chunks": chunks, "paths": [],
                             "embed_model": "m"}))
    if POSIX:
        p.chmod(0o600)


@pytest.mark.parametrize("v, why", [
    (_vec([float("nan"), 1.0]), "not a finite number"), (_vec([float("inf"), 1.0]), "not a finite number"),
    (_vec([float("-inf"), 1.0]), "not a finite number"), (_vec([0.0, 0.0]), "all zeros"),
    ("", "empty"),
])
def test_bad_stored_vectors_are_damage_and_rag_status_says_so(v, why):
    from kinetixai.rag import index
    from kinetixai import services
    _write_index([{"doc": 0, "text": "x", "v": v, "h": index._hash("x")}])
    with pytest.raises(index.RagError, match=why):
        services.rag_ask("x", llm=False)
    res = runner.invoke(cli.app, ["rag", "status", "--json"])
    out = json.loads(res.stdout)
    assert res.exit_code == 1 and out["ok"] is False and out["index"] is None and why in out["error"]
    res = runner.invoke(cli.app, ["rag", "status"])
    assert res.exit_code == 1 and "damaged" in res.stderr and "No index yet" not in res.output


def test_rag_status_on_a_refused_or_missing_index():
    res = runner.invoke(cli.app, ["rag", "status", "--json"])
    assert res.exit_code == 0 and json.loads(res.stdout) == {"index": None}
    _write_index([{"doc": 0, "text": "x"}])
    res = runner.invoke(cli.app, ["rag", "status", "--json"])
    assert res.exit_code == 0 and json.loads(res.stdout)["index"]["chunks"] == 1
    from kinetixai.rag import index
    index.index_path().write_text("{not json")
    assert runner.invoke(cli.app, ["rag", "status"]).exit_code == 1


def test_a_passage_whose_hash_does_not_match_is_damage():
    from kinetixai.rag import index
    from kinetixai import services
    _write_index([{"doc": 0, "text": "x", "v": _vec([1.0, 0.0]), "h": index._hash("other text")}])
    with pytest.raises(index.RagError, match="does not match its stored hash"):
        services.rag_ask("x", llm=False, confined=True)


@pytest.mark.parametrize("q", [[float("nan"), 1.0], [0.0, 0.0], [float("inf"), 0.0], []])
def test_a_bad_query_vector_falls_back_to_keywords_with_a_note(q, monkeypatch):
    from kinetixai.rag import index, ollama
    monkeypatch.setattr(ollama, "models", lambda url, client=None, why=None: ["m"])
    monkeypatch.setattr(ollama, "embed", lambda url, model, texts, c: [q])
    idx = {"docs": [{"key": "k", "title": "t"}], "embed_model": "m", "paths": [],
           "chunks": [{"doc": 0, "text": "attention", "v": _vec([1.0, 0.0]), "h": index._hash("attention")}]}
    sent = []
    out, mode = index.retrieve("attention", idx=idx, sent=sent, cfg={"ollama_url": "http://localhost:11434"})
    assert mode == "bm25" and any(s.startswith("fallback:") for s in sent)


def test_an_empty_zero_or_non_finite_new_embedding_is_not_stored():
    from kinetixai.rag import index
    for vec in ([], [0.0, 0.0], [float("nan"), 1.0], [float("inf"), 1.0]):
        with pytest.raises(net.SourceError):
            index._pack(vec)


def test_the_ollama_model_list_is_capped_at_1_mib(monkeypatch):
    from kinetixai.rag import ollama
    from conftest import REAL_OLLAMA_MODELS
    asked = []
    real = ollama.client

    def spy(url, timeout, deadline=None, max_bytes=None):
        asked.append((deadline, max_bytes))
        return real(url, timeout, deadline=deadline, max_bytes=max_bytes)
    monkeypatch.setattr(ollama, "client", spy)
    REAL_OLLAMA_MODELS("http://127.0.0.1:9")  # nothing listens: only the client's caps matter
    assert asked == [(ollama.TAGS_DEADLINE, ollama.MAX_TAGS_BYTES)] and ollama.MAX_TAGS_BYTES == 1024 * 1024
    big = json.dumps({"models": [{"name": "m" * 100}] * 20_000}).encode()  # about 2 MiB
    t = httpx.MockTransport(lambda r: httpx.Response(200, content=big))
    with httpx.Client(transport=t) as c:
        assert REAL_OLLAMA_MODELS("http://127.0.0.1:9", client=c) is None


def test_logout_with_kx_token_says_which_token_was_revoked(mock_http, monkeypatch):
    mock_http(lambda r: httpx.Response(200, json={"ok": True}))
    monkeypatch.setenv("KX_TOKEN", "kx_" + "k" * 40)
    res = runner.invoke(cli.app, ["logout"])
    assert res.exit_code == 0 and "Revoked the token in KX_TOKEN" in res.output
    assert "KX_TOKEN is still set" in res.stderr
    out = json.loads(runner.invoke(cli.app, ["logout", "--json"]).stdout)
    assert out["revoked_token"] == "KX_TOKEN"


@pytest.mark.parametrize("value", ["http://127.0.0.1:9/u:SECRET%40evil.example", "http://127.0.0.1:9/a%40b",
                                   "https://h.example/x%40y", "http://localhost:11434/%40"])
def test_a_percent_encoded_at_is_refused_like_a_literal_one(value, mock_http, monkeypatch):
    from kinetixai import urls
    assert "%40" in (urls.problem(value) or "") and urls.problem(value, userinfo=True)
    assert runner.invoke(cli.app, ["config", "set", "endpoint", value]).exit_code != 0
    assert "SECRET" not in config.load()["endpoint"]
    seen = mock_http(lambda r: httpx.Response(200, json={"user": {"email": "x@example.org"}}))
    res = runner.invoke(cli.app, ["login", "--endpoint", value, "--token-stdin"], input="kx_" + "p" * 40 + "\n")
    assert res.exit_code != 0 and seen == []
    monkeypatch.setenv("KINETIXAI_ENDPOINT", value)
    assert runner.invoke(cli.app, ["whoami"]).exit_code != 0 and seen == []


def test_a_refused_ollama_host_falls_back_to_the_local_default(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://h%40x.example:11434")
    assert config.load()["ollama_url"] == config.DEFAULTS["ollama_url"]


@pytest.mark.parametrize("bad", ["localhost:8080/a@b", "m@x", "a b", "x" * 201, ""])
def test_model_names_are_validated(bad):
    for key in ("ollama_model", "embed_model"):
        res = runner.invoke(cli.app, ["config", "set", key, bad])
        assert res.exit_code != 0, (key, bad)
    for good in ("llama3.1", "nomic-embed-text:latest", "hf.co/org/model:Q4_K_M"):
        assert runner.invoke(cli.app, ["config", "set", "ollama_model", good]).exit_code == 0
        assert config.load()["ollama_model"] == good


@pytest.mark.parametrize("enc", ["%40", "%2540", "%2540".upper(), "%40".lower()])
def test_encoded_at_is_hidden_in_every_refusal_message(enc, monkeypatch):
    value = f"http://127.0.0.1:9/u:ENCCANARY{enc}evil.example"
    for args, env in ((["whoami", "--json"], {"KINETIXAI_ENDPOINT": value}), (["whoami", "--endpoint", value], {}),
                      (["config", "set", "endpoint", value], {}), (["config", "set", "ollama_url", value], {}),
                      (["login", "--endpoint", value, "--token-stdin"], {}),
                      (["config", "show", "--json"], {"OLLAMA_HOST": value})):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        res = runner.invoke(cli.app, args, input="kx_" + "e" * 40 + "\n")
        assert "ENCCANARY" not in res.output, args
        for k in env:
            monkeypatch.delenv(k)
    assert "ENCCANARY" not in config.describe(value) and "ENCCANARY" not in config.redact_url(value)
    assert "ENCCANARY" not in config.mask(value) and "ENCCANARY" not in config.mask(f"see {value} now")
