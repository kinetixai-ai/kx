"""Minimal Ollama client (http://localhost:11434): list models, embed, chat."""
from __future__ import annotations

from urllib.parse import urlparse

import httpx

from .. import net
from ..api import is_loopback_host

SOURCE = "Ollama"


def _loopback(host: str | None) -> bool:
    host = (host or "").strip("[]")
    if is_loopback_host(host):
        return True
    try:
        import ipaddress
        ip = ipaddress.ip_address(host)
        mapped = getattr(ip, "ipv4_mapped", None)
        return bool(mapped and mapped.is_loopback)
    except ValueError:
        return False


def is_local(url: str) -> bool:
    """True only when the URL certainly points at this machine. The host must
    be loopback by both the stdlib parser and httpx's (which sends the
    request); a backslash, more than one '@' or any parse error is not local.
    Anything ambiguous counts as remote, which only ever turns Ollama off for
    agent requests."""
    if not isinstance(url, str) or "\\" in url or url.count("@") > 1:
        return False
    try:
        a = urlparse(url).hostname
        b = httpx.URL(url).host
    except (ValueError, httpx.InvalidURL):
        return False
    if not a or a.endswith(".") or (b or "").endswith("."):  # "localhost." can go to DNS
        return False
    return a.lower().strip("[]") == (b or "").lower().strip("[]") and _loopback(a) and _loopback(b)


def client(url: str, timeout: httpx.Timeout) -> httpx.Client:
    """An HTTP client for this Ollama URL. For a local Ollama the environment's
    proxy settings (HTTP_PROXY, ALL_PROXY, ...) are ignored, so text meant
    for this machine never goes through a proxy; a remote Ollama (the user's
    choice) keeps the user's proxy behaviour."""
    return httpx.Client(timeout=timeout, trust_env=not is_local(url))


def models(url: str, client: httpx.Client | None = None) -> list[str] | None:
    """Installed model names, or None when Ollama is not running."""
    own = client is None
    c = client or globals()["client"](url, httpx.Timeout(2.0, connect=1.0))
    try:
        r = c.get(url.rstrip("/") + "/api/tags")
        if r.status_code != 200:
            return None
        return [m.get("name", "") for m in (r.json().get("models") or [])]
    except (httpx.HTTPError, ValueError):
        return None
    finally:
        if own:
            c.close()


def has_model(installed: list[str] | None, name: str) -> bool:
    if not installed:
        return False
    want = name if ":" in name else name + ":latest"
    return any(m == name or m == want or m.split(":")[0] == name for m in installed)


def _json(r: httpx.Response) -> dict:
    """Ollama's JSON body; anything else (a proxy page, a captive portal) is a
    SourceError with a plain message, never a ValueError."""
    try:
        data = r.json()
    except ValueError:
        raise net.SourceError(SOURCE, f"the server did not answer like Ollama (HTTP {r.status_code}, not JSON).")
    if not isinstance(data, dict):
        raise net.SourceError(SOURCE, f"the server did not answer like Ollama (HTTP {r.status_code}).")
    return data


def embed(url: str, model: str, texts: list[str], client: httpx.Client) -> list[list[float]]:
    base = url.rstrip("/")
    r = net.request(client, "POST", base + "/api/embed", source=SOURCE, allow_404=True, retries=0,
                    json={"model": model, "input": texts})
    if r is not None:
        return _json(r).get("embeddings") or []
    # Ollama < 0.3 only has the single-prompt endpoint
    out = []
    for t in texts:
        r = net.request(client, "POST", base + "/api/embeddings", source=SOURCE, retries=0,
                        json={"model": model, "prompt": t})
        out.append(_json(r).get("embedding") or [])
    return out


def chat(url: str, model: str, messages: list[dict], client: httpx.Client) -> str:
    r = net.request(client, "POST", url.rstrip("/") + "/api/chat", source=SOURCE, retries=0,
                    json={"model": model, "messages": messages, "stream": False,
                          "options": {"temperature": 0.2}})
    return ((_json(r).get("message") or {}).get("content") or "").strip()
