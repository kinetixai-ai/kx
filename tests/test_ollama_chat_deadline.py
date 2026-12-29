"""The written answer of `kx rag ask` cannot outlast its total deadline, however slowly Ollama talks.

The RC8 QA pass reported that an Ollama /api/chat sending one byte every two seconds kept `rag ask`
running until it was killed at 150 s. The answer's total deadline is ANSWER_DEADLINE (300 s), so a
kill at 150 s happened before the deadline could fire: it did not show the deadline missing. These
tests show it directly, with a short deadline, on the exact client and call `rag ask` uses.
"""
import inspect
import time

import httpx
import pytest

from kinetixai import net
from kinetixai.rag import index, ollama
from test_decoded_caps_logout_files import _drip_server


@pytest.mark.parametrize("mode", ["headers", "body", "stall"])
def test_a_dribbling_or_stalled_chat_answer_stops_at_the_deadline(mode):
    s, port, _ = _drip_server(mode)
    url = f"http://127.0.0.1:{port}"
    try:
        t0 = time.monotonic()
        with ollama.client(url, httpx.Timeout(120.0, connect=5.0), deadline=1.0) as cl:
            with pytest.raises((net.DeadlineExceeded, net.SourceError)):
                ollama.chat(url, "any-model", [{"role": "user", "content": "q"}], cl)
        took = time.monotonic() - t0
        # The per-read timeout is 120 s: only the total deadline can have ended this.
        assert took < 4.0, f"the answer ran {took:.1f}s past a 1 s deadline"
    finally:
        s.close()


def test_rag_ask_builds_its_answer_client_with_the_total_deadline():
    src = inspect.getsource(index)
    assert "deadline=ANSWER_DEADLINE" in src, "rag ask must pass ANSWER_DEADLINE to the Ollama client"
    assert 0 < index.ANSWER_DEADLINE <= 600, "the total answer deadline must be bounded"
    assert index.ANSWER_DEADLINE >= index.ANSWER_TIMEOUT, "the total deadline must not be shorter than one silent read"
