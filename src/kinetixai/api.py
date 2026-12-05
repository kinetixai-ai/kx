"""Client for the KinetixAI API (ask, whoami, token self-revoke)."""
from __future__ import annotations

import ipaddress
from urllib.parse import urlparse

import httpx


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None, code: str | None = None,
                 retry_after: int | None = None, upgrade_url: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.retry_after = retry_after
        self.upgrade_url = upgrade_url


def is_loopback_host(host: str | None) -> bool:
    """Exactly 'localhost' or a loopback IP (127.0.0.0/8, ::1). Not '127.evil.com'."""
    host = (host or "").lower().rstrip(".")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _loopback(url: str) -> bool:
    try:
        return is_loopback_host(urlparse(url).hostname)
    except ValueError:
        return False


class KinetixApi:
    def __init__(self, endpoint: str, client: httpx.Client, token: str | None = None):
        self.endpoint = endpoint.rstrip("/")
        self.client = client
        self.token = token
        try:
            scheme = urlparse(self.endpoint).scheme
        except ValueError:
            raise ApiError(f"{self.endpoint!r} is not a valid endpoint.")
        if token and scheme != "https" and not _loopback(self.endpoint):
            raise ApiError(
                f"refusing to send your API token over plain http to {self.endpoint}. "
                "Use an https endpoint (or localhost for development)."
            )

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _call(self, method: str, path: str, **kwargs) -> dict:
        retry = kwargs.pop("retry", 0)
        try:
            r = self.client.request(method, f"{self.endpoint}{path}", headers=self._headers(), **kwargs)
        except httpx.TimeoutException:
            raise ApiError(f"{self.endpoint} timed out. Try again in a moment.")
        except httpx.TransportError as exc:
            if retry:  # only idempotent calls pass retry; a POST is never re-sent
                return self._call(method, path, retry=retry - 1, **kwargs)
            raise ApiError(f"could not reach {self.endpoint} ({exc.__class__.__name__}).")
        except (httpx.InvalidURL, httpx.UnsupportedProtocol, ValueError):
            raise ApiError(f"{self.endpoint!r} is not a valid endpoint. Fix it with `kx config set endpoint https://kinetixai.ai`.")
        except httpx.HTTPError as exc:
            raise ApiError(f"could not reach {self.endpoint} ({exc.__class__.__name__}).")
        if r.status_code == 404:
            raise ApiError(
                "the KinetixAI API is not available at this endpoint. "
                "Check it with `kx config get endpoint`.", 404)
        try:
            data = r.json()
        except ValueError:
            data = {}
        code = data.get("code") if isinstance(data, dict) else None
        upgrade = (self.endpoint + data["upgradeUrl"]) if isinstance(data, dict) and data.get("upgradeUrl") else None
        if r.status_code == 401:
            raise ApiError(data.get("error") or "not signed in. Run `kx login`.", 401, code)
        if r.status_code == 429:
            wait = r.headers.get("retry-after")
            secs = int(wait) if wait and wait.isdigit() else None
            msg = data.get("error") or "rate limited by KinetixAI. Wait a minute and try again."
            raise ApiError(msg, 429, code, retry_after=secs, upgrade_url=upgrade)
        if r.status_code >= 400:
            raise ApiError(data.get("error") or f"API returned {r.status_code}", r.status_code, code,
                           upgrade_url=upgrade)
        if isinstance(data, dict) and data.get("ok") is False and data.get("error"):
            raise ApiError(data["error"], r.status_code)
        return data if isinstance(data, dict) else {"data": data}

    def ask(self, question: str) -> dict:
        """POST /api/ask -> {answer, citations, grounded}."""
        return self._call("POST", "/api/ask", json={"question": question})

    def me(self) -> dict | None:
        """GET /api/auth/me -> the signed-in user, or None."""
        return self._call("GET", "/api/auth/me").get("user")

    def revoke_current(self) -> dict:
        """DELETE /api/auth/tokens?id=current: a token revoking itself."""
        return self._call("DELETE", "/api/auth/tokens", params={"id": "current"})

    # ── Paper Explainer (public) ─────────────────────────────────────────

    def explain(self, arxiv_id: str) -> dict:
        """GET /api/paper/explain?arxiv=ID -> a plain-language brief, grounded on the abstract.
        A brief someone already opened is free; a new one counts toward a small hourly limit."""
        return self._call("GET", "/api/paper/explain", params={"arxiv": arxiv_id},
                          timeout=httpx.Timeout(90.0, connect=10.0), retry=1)

    # ── My Paper Lab (workspace; paid plans) ─────────────────────────────

    def lab_list(self) -> dict:
        return self._call("GET", "/api/workspace/papers", retry=1)

    def lab_get(self, key: str) -> dict:
        return self._call("GET", "/api/workspace/papers", params={"key": key}, retry=1)

    def lab_add(self, link: str) -> dict:
        """Builds the lab if nobody has yet: can take up to two minutes."""
        return self._call("POST", "/api/workspace/papers", json={"link": link},
                          timeout=httpx.Timeout(180.0, connect=10.0))

    def lab_remove(self, key: str) -> dict:
        return self._call("DELETE", "/api/workspace/papers", params={"key": key})
