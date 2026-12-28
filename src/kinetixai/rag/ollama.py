"""Minimal Ollama client (http://localhost:11434): list models, embed, chat."""
from __future__ import annotations

import math

from urllib.parse import urlparse

import httpx

from .. import net

SOURCE = "Ollama"


def is_local(url: str) -> bool:
    """True only when the URL certainly points at this machine (kinetixai.urls)."""
    from ..urls import is_loopback
    return is_loopback(url)


def client(url: str, timeout: httpx.Timeout, deadline: float | None = None,
           max_bytes: int | None = None) -> httpx.Client:
    """An HTTP client for this Ollama URL. For a local Ollama the environment's
    proxy settings (HTTP_PROXY, ALL_PROXY, ...) are ignored, so text meant
    for this machine never goes through a proxy; a remote Ollama (the user's
    choice) keeps the user's proxy behaviour."""
    return net.cap(httpx.Client(timeout=timeout, trust_env=not is_local(url)), max_bytes or MAX_RESPONSE_BYTES, deadline)


REDIRECTED = "Ollama answered with a redirect; kx does not follow redirects for Ollama, so nothing was sent on."


def models(url: str, client: httpx.Client | None = None, why: list | None = None) -> list[str] | None:
    """Installed model names, or None when Ollama is not running. `why`, if
    given, gets a short reason when the answer was a redirect."""
    own = client is None
    c = client or globals()["client"](url, httpx.Timeout(2.0, connect=1.0), deadline=TAGS_DEADLINE,
                                      max_bytes=MAX_TAGS_BYTES)
    try:
        r = net.send_capped(c, "GET", url.rstrip("/") + "/api/tags", MAX_TAGS_BYTES, source=SOURCE)
        if 300 <= r.status_code < 400 and why is not None:
            why.append(REDIRECTED)
        if r.status_code != 200:
            return None
        data = r.json()
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            return None  # not Ollama: treated as not running
        return [str(m.get("name", "")) for m in models if isinstance(m, dict)]
    except (httpx.HTTPError, ValueError, net.SourceError):
        return None  # includes an over-size answer: not treated as a working Ollama
    finally:
        if own:
            c.close()


def digests(url: str, client: httpx.Client) -> dict[str, str] | None:
    """{model name: digest} from the local model list, or None when Ollama is
    not running or answers in an unexpected shape. Used to pin a model."""
    try:
        r = net.request(client, "GET", url.rstrip("/") + "/api/tags", source=SOURCE, retries=0, max_bytes=MAX_TAGS_BYTES)
        data = _json(r)
    except net.SourceError:
        return None
    items = data.get("models")
    if not isinstance(items, list):
        return None
    return {str(m.get("name", "")): str(m.get("digest", "")) for m in items if isinstance(m, dict)}


def has_model(installed: list[str] | None, name: str) -> bool:
    if not installed:
        return False
    want = name if ":" in name else name + ":latest"
    return any(m == name or m == want or m.split(":")[0] == name for m in installed)


def _json(r: httpx.Response) -> dict:
    """Ollama's JSON body; anything else (a proxy page, a captive portal) is a
    SourceError with a plain message, never a ValueError."""
    if 300 <= r.status_code < 400:
        raise net.SourceError(SOURCE, REDIRECTED[len("Ollama "):])
    if len(r.content) > MAX_RESPONSE_BYTES:
        raise net.SourceError(SOURCE, f"the answer is larger than {MAX_RESPONSE_BYTES // (1024 * 1024)} MiB.")
    try:
        data = r.json()
    except ValueError:
        raise net.SourceError(SOURCE, f"the server did not answer like Ollama (HTTP {r.status_code}, not JSON).")
    if not isinstance(data, dict):
        raise net.SourceError(SOURCE, f"the server did not answer like Ollama (HTTP {r.status_code}).")
    return data


def embed(url: str, model: str, texts: list[str], client: httpx.Client) -> list[list[float]]:
    base = url.rstrip("/")
    r = net.request(client, "POST", base + "/api/embed", source=SOURCE, allow_404=True, retries=0, max_bytes=MAX_RESPONSE_BYTES,
                    json={"model": model, "input": texts})
    if r is not None:
        return _vectors(_json(r).get("embeddings"), len(texts))
    # Ollama < 0.3 only has the single-prompt endpoint
    out = []
    for t in texts:
        r = net.request(client, "POST", base + "/api/embeddings", source=SOURCE, retries=0, max_bytes=MAX_RESPONSE_BYTES,
                        json={"model": model, "prompt": t})
        out += _vectors([_json(r).get("embedding")], 1)
    return out


MAX_VECTOR_VALUE = 1e6      # real embeddings are small; anything larger is not one
MAX_VECTOR_DIM = 65536
MAX_RESPONSE_BYTES = 64 * 1024 * 1024   # chat and embedding answers, enforced while streaming
MAX_TAGS_BYTES = 1024 * 1024            # the model list (kx doctor, kx rag): about 5,000 models
TAGS_DEADLINE = 10.0                    # seconds in total for the model list


def _number(x) -> bool:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        f = float(x)  # 10**400 raises OverflowError here
    except (OverflowError, ValueError):
        return False
    return math.isfinite(f) and abs(f) <= MAX_VECTOR_VALUE


def _vectors(value, want: int) -> list[list[float]]:
    """Exactly `want` non-empty lists of finite, bounded numbers, or a SourceError."""
    ok = (isinstance(value, list) and len(value) == want and all(
        isinstance(v, list) and 0 < len(v) <= MAX_VECTOR_DIM and all(_number(x) for x in v)
        for v in value))
    if not ok:
        raise net.SourceError(SOURCE, "the server returned embeddings in an unexpected shape.")
    return [[float(x) for x in v] for v in value]


def chat(url: str, model: str, messages: list[dict], client: httpx.Client,
         schema: dict | None = None, options: dict | None = None) -> str:
    """One non-streamed chat answer. `schema` (a JSON schema) asks Ollama for
    structured output; `options` overrides the sampling defaults. Callers that
    pass neither get exactly the request kx has always sent."""
    body = {"model": model, "messages": messages, "stream": False,
            "options": {"temperature": 0.2, **(options or {})}}
    if schema is not None:
        body["format"] = schema
    r = net.request(client, "POST", url.rstrip("/") + "/api/chat", source=SOURCE, retries=0, max_bytes=MAX_RESPONSE_BYTES,
                    json=body)
    msg = _json(r).get("message")
    content = msg.get("content") if isinstance(msg, dict) else None
    if msg is not None and not isinstance(msg, dict) or content is not None and not isinstance(content, str):
        raise net.SourceError(SOURCE, "the server returned a chat answer in an unexpected shape.")
    return (content or "").strip()
