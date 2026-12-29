"""A malformed line must not stop `kx mcp` answering.

The RC8 QA pass reported that one bad line (an empty line, garbage, truncated JSON or a JSON-RPC
batch array) wedged the server. Re-tested on 29 Dec 2026 with the bundled SDK (mcp 2.4.1) in every
order tried, including before `initialize` and between `initialize` and `initialized`: the server
kept answering every time. What does happen is that the SDK sends no JSON-RPC error for a line it
cannot parse (JSON-RPC 2.0 asks for -32700 with id null); the most likely reading of the QA result is
that its harness waited for that reply and took the silence for a wedge.

These tests guard the part that matters to an agent, that the next real request is answered, so a
future SDK upgrade that does wedge is caught. The missing error reply is upstream behaviour and is
recorded here, not worked around: well-behaved clients never send such lines, and wrapping the SDK's
stdio would add risk to a release candidate for little gain. Hand-written JSON-RPC on purpose: an
SDK client would never send these lines.
"""
import json
import os
import select
import subprocess
import sys
import time

import pytest

INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}


def _env(tmp_path):
    from conftest import clean_env
    return clean_env(KX_CONFIG_DIR=str(tmp_path / "c"), KX_DATA_DIR=str(tmp_path / "d"), KX_NO_KEYRING="1",
                     HTTPS_PROXY="http://127.0.0.1:9", HTTP_PROXY="http://127.0.0.1:9", NO_PROXY="")


class Server:
    def __init__(self, tmp_path):
        self.p = subprocess.Popen([sys.executable, "-m", "kinetixai", "mcp"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=_env(tmp_path))
        self.buf = b""

    def send_raw(self, b: bytes):
        self.p.stdin.write(b)
        self.p.stdin.flush()

    def send(self, obj):
        self.send_raw((json.dumps(obj) + "\n").encode())

    def read(self, timeout=10.0):
        """Next JSON-RPC message from stdout, or None on timeout."""
        end = time.monotonic() + timeout
        while b"\n" not in self.buf:
            left = end - time.monotonic()
            if left <= 0:
                return None
            r, _, _ = select.select([self.p.stdout], [], [], left)
            if not r:
                return None
            chunk = os.read(self.p.stdout.fileno(), 65536)
            if not chunk:
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)

    def until_id(self, want, timeout=10.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            m = self.read(end - time.monotonic())
            if m is None:
                return None
            if m.get("id") == want:
                return m
        return None

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.p.kill()


@pytest.fixture
def server(tmp_path):
    s = Server(tmp_path)
    s.send(INIT)
    assert s.until_id(1, 30) is not None, "server did not initialise"
    s.send(INITIALIZED)
    yield s
    s.close()


@pytest.mark.skipif(sys.platform == "win32", reason="select() on pipes")
@pytest.mark.parametrize("bad", [
    b"\n",                                              # a bare empty line
    b"   \r\n",                                         # whitespace only
    b"this is not json\n",                              # garbage
    b'{"jsonrpc": "2.0", "id": 7, "met\n',              # truncated
    b'[{"jsonrpc":"2.0","id":8,"method":"tools/list"}]\n',  # a batch, which MCP does not use
    b"42\n",                                            # valid JSON, not a request object
])
def test_server_survives_a_malformed_line(server, bad):
    server.send_raw(bad)
    server.send({"jsonrpc": "2.0", "id": 99, "method": "tools/list"})
    got = server.until_id(99, 15)
    assert got is not None, "server stopped answering after a malformed line"
    assert "result" in got and got["result"]["tools"]


@pytest.mark.skipif(sys.platform == "win32", reason="select() on pipes")
def test_server_survives_several_malformed_lines_in_a_row(server):
    server.send_raw(b"\n\ngarbage\n[1,2]\n{\"half\":\n")
    server.send({"jsonrpc": "2.0", "id": 5, "method": "tools/list"})
    assert server.until_id(5, 15) is not None, "server wedged"
