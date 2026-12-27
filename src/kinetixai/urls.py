"""One place that decides what host a URL points at and whether it is this
machine. Every client kx builds (KinetixAI endpoint, Ollama, doctor probes)
and every rule that depends on it (proxy bypass, plain-http token rule,
redirects, labels) asks this module, so they can never disagree.

`problem()` refuses URLs that parsers or resolvers could read differently:
more than one '@', an '@' after the host, a backslash, whitespace or control characters, non-ASCII
or empty hosts, a trailing dot, non-canonical IPv4 forms (127.1, 0x7f.0.0.1,
127.000.000.001), percent-encoded hosts, the unspecified addresses (0.0.0.0,
::), a scheme other than http/https (in any case), a ?query or #fragment, or
the stdlib's and httpx's parsers seeing different hosts. `host()` and `is_loopback()` treat any URL with a
problem as having no host / not loopback.
"""
from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

import httpx

# Hosts an IPv4 resolver would read as a number: dotted parts that are all decimal
# digits or 0x-hex (127.1, 0x7f.0.0.1, 127.000.000.001). Names like cafe.de are not.
_NUMERIC_HOST = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)(?:\.(?:0x[0-9a-f]*|[0-9]+))*\.?$", re.IGNORECASE)


def _parsed_host(url: str) -> str | None:
    try:
        a = urlsplit(url).hostname
        b = httpx.URL(url).host
    except (ValueError, httpx.InvalidURL):
        return None
    if not a or not b:
        return None
    a, b = a.lower().strip("[]"), b.lower().strip("[]")
    return a if a == b else None


def problem(url, userinfo: bool = False) -> str | None:
    """Why kx will not use this URL, or None. `userinfo` allows user:password@."""
    if not isinstance(url, str) or not url:
        return "it is empty"
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        return "it contains whitespace or control characters"
    if not url.isascii():
        return "it contains non-ASCII characters"
    if "\\" in url:
        return "it contains a backslash"
    if url.count("@") > 1:
        return "it contains more than one '@'"
    if "?" in url or "#" in url:
        return "it has a ?query or #fragment (they can hold secrets)"
    try:
        parts = urlsplit(url)
        parts.port  # raises ValueError on a bad port
    except ValueError:
        return "it is not a valid URL"
    if parts.scheme not in ("http", "https"):  # urlsplit lowercases, so HTTP:// is fine
        return "it is not an http(s) URL"
    if "%40" in url:
        # a percent-encoded '@' (%40) can disguise user info or a host in the same way
        return "it contains a percent-encoded '@' (%40)"
    if "@" in url and "@" not in parts.netloc:
        # https://u:1234/SECRET@127.0.0.1 goes to host 'u', port 1234, but reads as
        # 127.0.0.1: an '@' is only ever allowed in the user info part
        return "it contains an '@' after the host (in the path), which can disguise where it goes"
    if "%" in parts.netloc:
        return "its host is percent-encoded"
    if not userinfo and (parts.username is not None or parts.password is not None or "@" in parts.netloc):
        return "it contains a user name or password (before an @), which is not allowed here"
    raw = parts.hostname or ""
    if not raw:
        return "it has no host"
    if raw.endswith("."):
        return "its host ends with a dot"
    if _NUMERIC_HOST.match(raw):
        try:
            canonical = str(ipaddress.IPv4Address(raw))
        except ValueError:
            canonical = None
        if canonical != raw:
            return "its host is a non-canonical IP address"
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        ip = None
    if ip is not None:
        mapped = getattr(ip, "ipv4_mapped", None)
        if ip.is_unspecified or (mapped is not None and mapped.is_unspecified):
            return "its host is the unspecified address (0.0.0.0 or ::); use localhost or 127.0.0.1"
    if _parsed_host(url) is None:
        return "its host is read differently by different URL parsers"
    return None


def host(url) -> str | None:
    """The host a request to this URL goes to, or None for a URL with a problem."""
    if problem(url, userinfo=True):
        return None
    return _parsed_host(url)


def has_userinfo(url) -> bool:
    try:
        p = urlsplit(url)
        return p.username is not None or p.password is not None or "@" in p.netloc
    except (ValueError, TypeError, AttributeError):
        return False


def _loopback_host(h: str) -> bool:
    if h == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return ip.is_loopback or bool(mapped and mapped.is_loopback)


def is_loopback(url) -> bool:
    """True only for an unambiguous URL whose host is this machine."""
    h = host(url)
    return bool(h) and _loopback_host(h)
