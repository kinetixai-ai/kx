"""Client for the KinetixAI API (ask, whoami, token self-revoke)."""
from __future__ import annotations

from urllib.parse import urlparse

import httpx

from . import net


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _loopback(url: str) -> bool:
    from .urls import is_loopback
    return is_loopback(url)  # the one host decision every client uses


def _err(data) -> str | None:
    """The API's error message, whatever shape the body has."""
    e = data.get("error") if isinstance(data, dict) else None
    return e if isinstance(e, str) and e.strip() else None


class KinetixApi:
    def __init__(self, endpoint: str, client: httpx.Client, token: str | None = None):
        self.endpoint = endpoint.rstrip("/")
        self.client = client
        self.token = token
        from .config import redact_url
        self.shown = redact_url(self.endpoint)  # for messages: no password
        from .urls import problem
        why = problem(self.endpoint)
        if why:
            raise ApiError(f"the endpoint ({self.shown}) is refused: {why}. Fix it with `kx config set endpoint`.")
        try:
            scheme = urlparse(self.endpoint).scheme
        except ValueError:
            raise ApiError(f"{self.shown!r} is not a valid endpoint.")
        if scheme != "https" and not _loopback(self.endpoint):
            # Every call carries the token or a question: plain http only to this machine.
            raise ApiError(
                f"refusing to send your {'API token' if token else 'question'} over plain http to {self.shown}. "
                "Use an https endpoint (or localhost for development). Nothing was sent."
            )

    def client_deadline(self) -> str:
        d = getattr(getattr(self.client, "_transport", None), "deadline", None)
        return f"{d:g} s" if d else "its time limit"

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _call(self, method: str, path: str, **kwargs) -> dict:
        try:
            # Never follow a redirect: the request carries the token and maybe the question.
            r = self.client.request(method, f"{self.endpoint}{path}", headers=self._headers(),
                                    follow_redirects=False, **kwargs)
            self.last_status = r.status_code
        except net.ResponseTooLarge as exc:
            raise ApiError(f"{self.shown} sent an answer {exc}; kx stopped reading it.")
        except net.EncodingRefused as exc:
            raise ApiError(f"{self.shown} sent an answer kx will not decode ({exc}).")
        except net.DeadlineExceeded:
            raise ApiError(f"{self.shown} took too long in total (more than {self.client_deadline()}); "
                           "kx stopped waiting.")
        except httpx.TimeoutException:
            raise ApiError(f"{self.shown} timed out. Try again in a moment.")
        except (httpx.InvalidURL, httpx.UnsupportedProtocol, ValueError):
            raise ApiError(f"{self.shown!r} is not a valid endpoint. Fix it with `kx config set endpoint https://kinetixai.ai`.")
        except httpx.HTTPError as exc:
            raise ApiError(f"could not reach {self.shown} ({exc.__class__.__name__}).")
        if 300 <= r.status_code < 400:
            # Redirects are never followed for API calls (they carry the token and maybe the question).
            raise ApiError(f"{self.shown} answered with a redirect (HTTP {r.status_code}); kx did not follow it "
                           "and nothing was re-sent. Set the endpoint to the final address with "
                           "`kx config set endpoint`.", r.status_code)
        if r.status_code == 404:
            raise ApiError(
                "the KinetixAI API is not available at this endpoint. "
                "Check it with `kx config get endpoint`.", 404)
        try:
            data = r.json()
        except ValueError:
            data = None
        if 200 <= r.status_code < 300 and r.content and not isinstance(data, dict):
            raise ApiError(f"{self.shown} did not answer like the KinetixAI API (HTTP {r.status_code}, "
                           "not a JSON object). Check the endpoint with `kx config get endpoint`.", r.status_code)
        if data is None:
            data = {}
        if r.status_code == 401:
            raise ApiError(_err(data) or "not signed in. Run `kx login`.", 401)
        if r.status_code == 429:
            raise ApiError("rate limited by KinetixAI. Wait a minute and try again.", 429)
        if r.status_code >= 400:
            raise ApiError(_err(data) or f"API returned {r.status_code}", r.status_code)
        if isinstance(data, dict) and data.get("ok") is False and data.get("error"):
            raise ApiError(data["error"], r.status_code)
        return data if isinstance(data, dict) else {"data": data}

    def ask(self, question: str) -> dict:
        """POST /api/ask -> {answer, citations, grounded}."""
        data = self._call("POST", "/api/ask", json={"question": question})
        if not isinstance(data.get("answer"), str) or not data["answer"].strip():
            raise ApiError(f"{self.shown} returned no answer kx could read. Try again, or check the endpoint "
                           "with `kx config get endpoint`.")
        return data

    def me(self) -> dict | None:
        """GET /api/auth/me -> the signed-in user, or None."""
        data = self._call("GET", "/api/auth/me")
        if "user" not in data:
            raise ApiError(f"{self.shown} did not answer like the KinetixAI API (no user field). Check the "
                           "endpoint with `kx config get endpoint`.")
        user = data["user"]
        if user is not None and not isinstance(user, dict):
            raise ApiError(f"{self.shown} returned a user kx could not read.")
        return user

    def revoke_current(self) -> dict:
        """DELETE /api/auth/tokens?id=current: a token revoking itself."""
        data = self._call("DELETE", "/api/auth/tokens", params={"id": "current"})
        confirmed = getattr(self, "last_status", None) == 204 or data.get("ok") is True or data.get("revoked") is True
        if not confirmed:
            raise ApiError(f"{self.shown} did not confirm that the token was revoked; it may still be valid.")
        return data
