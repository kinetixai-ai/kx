"""Where the personal API token lives.

Order of preference:
  1. KX_TOKEN in the environment (CI, scripts; never written anywhere)
  2. the OS keyring (macOS Keychain, Windows Credential Manager, Secret
     Service on Linux) when the optional `keyring` package is installed and
     has a working backend
  3. credentials.json in the config directory, created owner-only (0600) on
     macOS/Linux; on Windows it sits in the per-user profile directory.

Tokens are stored per endpoint, so a localhost token never gets sent to
kinetixai.ai and vice versa. KX_TOKEN follows the same rule: it is used only
for https://kinetixai.ai, a loopback endpoint, or the endpoint named in
KX_TOKEN_ENDPOINT, so an endpoint changed by a settings file, a CI variable or
a direnv file never receives it. The token is never printed.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from . import config
from .api import ApiError

SERVICE = "kinetixai"
TOKEN_RE = re.compile(r"^kx_[A-Za-z0-9_-]{20,128}$")


def valid(token: str) -> bool:
    return bool(TOKEN_RE.match((token or "").strip()))


def creds_path() -> Path:
    return config.config_dir() / "credentials.json"


def _keyring(any_store: bool = False):
    """The OS keyring, or None. any_store=True (logout) looks there even when the
    settings say token_store=file or were refused: removing a token is always
    allowed, and a token left behind would stay valid."""
    if os.environ.get("KX_NO_KEYRING") == "1":
        return None
    if not any_store and config.get("token_store") == "file":
        return None
    if not any_store and config.refusal():
        # The settings file (which may say token_store=file) was refused: do not guess
        # the keyring; use the file store, which has its own checks.
        return None
    try:
        import keyring
        from keyring.backends import fail
    except Exception:
        return None
    try:
        kr = keyring.get_keyring()
        if isinstance(kr, fail.Keyring) or getattr(kr, "priority", 1) <= 0:
            return None
    except Exception:
        return None
    return keyring


MAX_CREDENTIALS_BYTES = 1024 * 1024


class CredentialsRefused(ApiError):
    """The token file is not trusted: nothing is sent and it is not overwritten."""


def _read_file() -> dict:
    """The token file, through the same checks as kx's other private files
    (config.read_private_bytes: no symbolic link, this OS user's, not writable
    by others; tightened to 0600). A refused file raises, so nothing is sent
    with a token kx cannot trust and the file is never overwritten."""
    p = creds_path()
    try:
        raw = config.read_private_bytes(p, MAX_CREDENTIALS_BYTES, strict="any")
    except config.UnsafeFile as exc:
        raise CredentialsRefused(f"the token file {exc}. kx will not use or replace it, and nothing was "
                                   "sent. Fix or remove it (in kx's config directory), then run `kx login`.")
    if raw is None:
        return {}
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise CredentialsRefused("the token file is not valid JSON. kx will not use or replace it, and "
                                   "nothing was sent. Remove it (in kx's config directory), then run `kx login`.")
    return data if isinstance(data, dict) else {}


def _write_file(data: dict) -> None:
    # Owner-only from the first byte, a fresh temp file (O_EXCL), then os.replace.
    config.write_text_atomic(creds_path(), json.dumps(data, indent=2), private=True)


class StoreError(ApiError):
    """The keyring or the token file could not be read or changed."""


def load_stored(endpoint: str) -> tuple[str | None, str | None]:
    """(token, where) from the keyring or the file, ignoring KX_TOKEN, for logout.
    Unlike load(), keyring errors are raised (StoreError), not swallowed."""
    endpoint = endpoint.rstrip("/")
    kr = _keyring(any_store=True)
    if kr is not None:
        try:
            tok = kr.get_password(SERVICE, endpoint)
        except Exception as exc:  # noqa: BLE001 - any keyring backend error
            raise StoreError(f"the keyring could not be read ({exc.__class__.__name__})")
        if tok:
            return tok, "keyring"
    tok = _read_file().get(endpoint)  # CredentialsRefused if the file is refused
    return (tok, "file") if tok else (None, None)


def remove_stored(endpoint: str, where: str) -> None:
    """Remove the stored token; raise StoreError if it could not be removed."""
    endpoint = endpoint.rstrip("/")
    if where == "keyring":
        kr = _keyring(any_store=True)
        try:
            kr.delete_password(SERVICE, endpoint)
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"the keyring entry could not be removed ({exc.__class__.__name__})")
        # a copy in the file (from an older kx) goes too
    try:
        data = _read_file()
        if endpoint in data:
            del data[endpoint]
            _write_file(data)
    except CredentialsRefused as exc:
        if where == "keyring":
            raise StoreError(f"it was removed from the keyring, but {str(exc).split('. kx will')[0]}")
        raise
    except OSError as exc:
        raise StoreError(f"the token file could not be updated ({exc.strerror or exc.__class__.__name__})")


def check_store() -> None:
    """Raise CredentialsRefused now if the token file is refused. Checked whatever
    the backend: saving to the keyring also removes the token from the file."""
    _read_file()


def store_name() -> str:
    return "keyring" if _keyring() else "file"


def save(endpoint: str, token: str) -> str:
    """Store the token for an endpoint. Returns where it went ('keyring' or a file path)."""
    endpoint = endpoint.rstrip("/")
    kr = _keyring()
    if kr is not None:
        try:
            kr.set_password(SERVICE, endpoint, token)
            _forget_file(endpoint)
            return "keyring"
        except Exception:
            pass  # fall through to the file
    data = _read_file()
    data[endpoint] = token
    _write_file(data)
    return str(creds_path())


DEFAULT_ENDPOINT = "https://kinetixai.ai"


def _origin(url: str) -> str:
    """scheme://host[:port] in lower case, without a default port or path: how endpoints are compared."""
    from urllib.parse import urlsplit
    try:
        u = urlsplit((url or "").strip())
        port = u.port
    except ValueError:
        return ""
    if not u.scheme or not u.hostname or u.username or u.password:
        return ""
    default = {"https": 443, "http": 80}.get(u.scheme.lower())
    return f"{u.scheme.lower()}://{u.hostname.lower()}" + (f":{port}" if port and port != default else "")


def env_token_allowed(endpoint: str) -> bool:
    """KX_TOKEN goes only to kinetixai.ai, a loopback endpoint (local development),
    or the endpoint the user named for it in KX_TOKEN_ENDPOINT."""
    from .urls import is_loopback
    ep = _origin(endpoint)
    named = _origin(os.environ.get("KX_TOKEN_ENDPOINT") or "")
    return bool(ep) and (ep == DEFAULT_ENDPOINT or (bool(named) and ep == named) or is_loopback(endpoint))


def env_token(endpoint: str) -> str | None:
    """KX_TOKEN for this endpoint, or None (unset, or not for this endpoint)."""
    env = (os.environ.get("KX_TOKEN") or "").strip()
    return env if env and env_token_allowed(endpoint) else None


def env_token_refused(endpoint: str) -> bool:
    """KX_TOKEN is set but this endpoint may not receive it."""
    return bool((os.environ.get("KX_TOKEN") or "").strip()) and not env_token_allowed(endpoint)


def load(endpoint: str, any_store: bool = False) -> str | None:
    env = env_token(endpoint)
    if env:
        return env
    if env_token_refused(endpoint):
        # Set for another endpoint: never fall back to a stored token silently either.
        return None
    endpoint = endpoint.rstrip("/")
    kr = _keyring(any_store)
    if kr is not None:
        try:
            tok = kr.get_password(SERVICE, endpoint)
            if tok:
                return tok
        except Exception:
            pass
    return _read_file().get(endpoint)


def source(endpoint: str) -> str | None:
    """Where the active token comes from: 'env', 'keyring', 'file' or None."""
    if env_token(endpoint):
        return "env"
    if env_token_refused(endpoint):
        return None
    endpoint = endpoint.rstrip("/")
    kr = _keyring()
    if kr is not None:
        try:
            if kr.get_password(SERVICE, endpoint):
                return "keyring"
        except Exception:
            pass
    return "file" if _read_file().get(endpoint) else None


def _forget_file(endpoint: str) -> None:
    data = _read_file()
    if endpoint in data:
        del data[endpoint]
        _write_file(data)


def delete(endpoint: str, any_store: bool = False) -> bool:
    """Remove the token from the keyring, then from the file. If the file is
    refused after the keyring copy was removed, CredentialsRefused says so
    (keyring_removed=True), so the caller can report what actually happened."""
    endpoint = endpoint.rstrip("/")
    found = False
    kr = _keyring(any_store)
    if kr is not None:
        try:
            if kr.get_password(SERVICE, endpoint):
                kr.delete_password(SERVICE, endpoint)
                found = True
        except Exception:
            pass
    try:
        data = _read_file()
    except CredentialsRefused as exc:
        exc.keyring_removed = found
        raise
    if data.get(endpoint):
        _forget_file(endpoint)
        found = True
    return found
