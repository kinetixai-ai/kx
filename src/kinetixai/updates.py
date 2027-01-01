"""A once-a-day "a newer kx is out" notice, like the warn-if-update-available
plugin other CLIs use.

Rules: never on stdout, never when output is piped or in CI, never more than
one network call a day, a short timeout, and any failure is silent. Turn it
off with KX_NO_UPDATE_CHECK=1 or `kx config set update_check off`.
"""
from __future__ import annotations

import json
import re
import os
import sys
import time

import httpx

from . import __version__, config, net

PYPI = "https://pypi.org/pypi/kinetixai/json"
EVERY = 24 * 3600
CI_VARS = ("CI", "GITHUB_ACTIONS", "BUILDKITE", "GITLAB_CI", "JENKINS_URL", "TF_BUILD")


def _state_path():
    return config.data_dir() / "cache" / "update-check.json"


def enabled() -> bool:
    if os.environ.get("KX_NO_UPDATE_CHECK", "").strip() not in ("", "0"):
        return False
    if os.environ.get("KX_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return False  # offline means no network at all, the update check included
    if any(os.environ.get(v) for v in CI_VARS):
        return False
    if config.get("update_check", "on") == "off":
        return False
    try:
        return sys.stderr.isatty()
    except (AttributeError, ValueError):
        return False


def _ver(v: str) -> tuple:
    from .feeds import _ver as parse
    return parse(v)


# A release version as PyPI writes it (0.3.0, 0.3.1rc1, 1.0.0.post1): nothing else is ever shown,
# so a tampered cache or answer cannot put terminal escape codes on screen.
_VERSION_RE = re.compile(r"^\d{1,4}(?:\.\d{1,6}){1,3}(?:(?:a|b|rc|\.post|\.dev)\d{1,6})?$")


def _clean(v) -> str | None:
    return v if isinstance(v, str) and _VERSION_RE.fullmatch(v) else None


def latest(client: httpx.Client | None = None, now: float | None = None) -> str | None:
    """Latest release on PyPI, from a daily cache. None if unknown."""
    now = now or time.time()
    path = _state_path()
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    if now - float(state.get("checked_at") or 0) < EVERY:
        return _clean(state.get("latest"))
    own = client is None
    c = client or net.client(timeout=httpx.Timeout(2.0, connect=1.5))
    found = None
    try:
        r = c.get(PYPI)
        if r.status_code == 200:
            found = _clean((r.json().get("info") or {}).get("version"))
    except (httpx.HTTPError, ValueError):
        found = None
    finally:
        if own:
            c.close()
    try:
        config.write_text_atomic(path, json.dumps({"checked_at": now, "latest": found or _clean(state.get("latest"))}), private=True)
    except OSError:
        pass
    return found or _clean(state.get("latest"))


def notice(client: httpx.Client | None = None) -> str | None:
    """The one-line message to show, or None."""
    new = latest(client)
    if new and _ver(new) > _ver(__version__):
        return f"kx {new} is available (you have {__version__}). Upgrade: pipx upgrade kinetixai"
    return None


def maybe_print() -> None:
    if not enabled():
        return
    try:
        msg = notice()
    except Exception:  # noqa: BLE001 - an update check must never break a command
        return
    if msg:
        print(f"\n{msg}", file=sys.stderr)
