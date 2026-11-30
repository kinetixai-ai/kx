"""Rules for fetching a URL kx did not build itself.

A PDF link from a paper's metadata (OpenAlex, Semantic Scholar) or a
redirect is chosen by a third party. Fetching it blindly lets that party
point kx at a service on the user's own network or the cloud metadata
endpoint (SSRF). So, for such URLs:

  * https only (an http:// link is upgraded to https, never fetched as is);
  * no credentials in the URL;
  * the host is resolved and EVERY address must be public: loopback,
    private, link-local, CGNAT, multicast, reserved, unspecified and cloud
    metadata addresses (169.254.169.254, fd00:ec2::254, 100.100.100.200)
    are refused, including IPv4-mapped/6to4/Teredo forms;
  * redirects are followed by hand, at most Limits.max_redirects, and each
    hop is checked the same way;
  * the response must have an allowed content type and stay under a byte cap;
  * the client's timeouts apply to every hop.

Known limit: the address is checked, then httpx resolves the name again
when it connects. A DNS server that answers differently the second time
(rebinding) is not stopped by this check alone.
"""
from __future__ import annotations

import ipaddress
import re
import socket
from typing import Callable, Iterable
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

METADATA_IPS = {ipaddress.ip_address(a) for a in
                ("169.254.169.254", "169.254.170.2", "100.100.100.200", "fd00:ec2::254")}
BLOCKED_HOSTNAMES = {"localhost", "metadata", "metadata.google.internal", "metadata.goog"}

# Patched in tests so they stay offline.
resolve: Callable[[str, int], list[str]] = lambda host, port: sorted(
    {ai[4][0] for ai in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)})


class UrlPolicyError(ValueError):
    """A URL kx refuses to fetch. The message is safe to show."""


def _ip_blocked(ip: ipaddress._BaseAddress) -> str | None:
    if ip in METADATA_IPS:
        return "a cloud metadata address"
    if isinstance(ip, ipaddress.IPv6Address):
        for inner in (ip.ipv4_mapped, ip.sixtofour, (ip.teredo or (None, None))[1]):
            if inner is not None:
                why = _ip_blocked(inner)
                if why:
                    return why
    if ip.is_loopback:
        return "a loopback address"
    if ip.is_link_local:
        return "a link-local address"
    if ip.is_private:
        return "a private address"
    if ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return "a reserved address"
    if not ip.is_global:
        return "a non-public address"
    return None


def check_url(url: str, *, upgrade_http: bool = False) -> str:
    """Return the URL to fetch (https), or raise UrlPolicyError."""
    if not isinstance(url, str) or not url.strip():
        raise UrlPolicyError("empty URL.")
    url = url.strip()
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme == "http" and upgrade_http:
        parts = parts._replace(scheme="https")
        scheme = "https"
        url = urlunsplit(parts)
    if scheme != "https":
        raise UrlPolicyError(f"only https URLs are fetched, not {scheme or 'scheme-less'} ({url}).")
    if parts.username or parts.password:
        raise UrlPolicyError("URLs with credentials are not fetched.")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise UrlPolicyError(f"URL has no host ({url}).")
    if host in BLOCKED_HOSTNAMES or host.endswith((".localhost", ".internal", ".local")):
        raise UrlPolicyError(f"{host} is a local or metadata host; not fetched.")
    try:
        port = parts.port or 443
    except ValueError:
        raise UrlPolicyError(f"bad port in {url}.")
    if re.fullmatch(r"[0-9a-fx.]+", host) and re.fullmatch(r"(0x[0-9a-f]+|[0-9]+)(\.(0x[0-9a-f]+|[0-9]+))*", host):
        try:
            ipaddress.ip_address(host)
        except ValueError:
            # 2130706433, 0x7f.1, 017700000001: the resolver reads these as IPs.
            raise UrlPolicyError(f"{host} is a non-standard IP address form; not fetched.")
    try:
        literal = ipaddress.ip_address(host)
        addrs: Iterable[str] = [str(literal)]
    except ValueError:
        try:
            addrs = resolve(host, port)
        except OSError as exc:
            raise UrlPolicyError(f"could not resolve {host} ({exc.__class__.__name__}).")
    addrs = list(addrs)
    if not addrs:
        raise UrlPolicyError(f"{host} has no address.")
    for a in addrs:
        why = _ip_blocked(ipaddress.ip_address(a.split("%", 1)[0]))
        if why:
            raise UrlPolicyError(f"{host} resolves to {a}, {why}; not fetched.")
    return url


def fetch_to(client: httpx.Client, url: str, dest, *, max_bytes: int, max_redirects: int = 5,
             content_types: tuple[str, ...] = (), magic: bytes = b"",
             upgrade_http: bool = True) -> int:
    """Stream a checked URL into the open binary file `dest`. Returns bytes written.

    A response with a Content-Type must have one in `content_types`; one with
    none must start with `magic` (when given)."""
    current = check_url(url, upgrade_http=upgrade_http)
    for _hop in range(max_redirects + 1):
        with client.stream("GET", current, follow_redirects=False) as resp:
            if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                current = check_url(urljoin(current, resp.headers["location"]),
                                    upgrade_http=upgrade_http)
                continue
            if resp.status_code >= 400:
                raise UrlPolicyError(f"download failed (HTTP {resp.status_code}).")
            ctype = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if content_types and ctype and ctype not in content_types:
                raise UrlPolicyError(f"unexpected content type {ctype or 'none'!r} "
                                     f"(expected {', '.join(content_types)}).")
            length = resp.headers.get("content-length", "")
            if length.isdigit() and int(length) > max_bytes:
                raise UrlPolicyError(f"file is {int(length)} bytes, over the {max_bytes} byte limit "
                                     "(raise it with KX_MAX_DOWNLOAD_BYTES).")
            written = 0
            head = b""
            for chunk in resp.iter_bytes():
                if magic and len(head) < len(magic):
                    head += chunk[:len(magic) - len(head)]
                    if len(head) >= len(magic) and not head.startswith(magic):
                        raise UrlPolicyError(f"the response is not the expected file type "
                                             f"(does not start with {magic!r}).")
                written += len(chunk)
                if written > max_bytes:
                    raise UrlPolicyError(f"download passed the {max_bytes} byte limit "
                                         "(raise it with KX_MAX_DOWNLOAD_BYTES).")
                dest.write(chunk)
            if magic and not head.startswith(magic):
                raise UrlPolicyError("the response is empty or not the expected file type.")
            return written
    raise UrlPolicyError(f"more than {max_redirects} redirects.")


# ── fixed-host fetching (GitHub ingestion) ───────────────────────────────

GITHUB_HOSTS = {"github.com", "www.github.com", "api.github.com", "raw.githubusercontent.com",
                "codeload.github.com", "objects.githubusercontent.com"}


def host_allowlist_hook(hosts: set[str]):
    """An httpx request hook: every request, redirects included, must be
    https to one of `hosts`. httpx runs request hooks on every hop."""
    def hook(request: httpx.Request) -> None:
        if request.url.scheme != "https" or (request.url.host or "").lower() not in hosts:
            raise UrlPolicyError(f"refusing to fetch {request.url.scheme}://{request.url.host}: "
                                 f"only https to {', '.join(sorted(hosts))}.")
    return hook


def restrict_client(client: httpx.Client, hosts: set[str], max_redirects: int = 5) -> httpx.Client:
    hooks = dict(client.event_hooks)
    hooks["request"] = list(hooks.get("request", [])) + [host_allowlist_hook(hosts)]
    client.event_hooks = hooks
    client.max_redirects = max_redirects
    return client


def github_source(source: str) -> str | None:
    """The URL when `source` is an https GitHub URL; raise for http or look-alikes."""
    s = (source or "").strip()
    parts = urlsplit(s if "://" in s else "")
    if not parts.scheme:
        return None
    host = (parts.hostname or "").lower()
    if host not in ("github.com", "www.github.com"):
        return None
    if parts.scheme.lower() != "https":
        raise UrlPolicyError(f"only https GitHub URLs are accepted, not {parts.scheme}://.")
    if parts.username or parts.password:
        raise UrlPolicyError("URLs with credentials are not accepted.")
    return s
