"""HTTP plumbing shared by every source: one client shape, polite retries,
and errors that say which service failed and what to do about it."""
from __future__ import annotations

import threading
import time
import zlib
from email.utils import parsedate_to_datetime
from typing import Any

import httpcore
import httpx

from . import __version__

UA = f"kinetixai-cli/{__version__} (+https://kinetixai.ai/cli/)"
TIMEOUT = httpx.Timeout(20.0, connect=10.0)
MAX_WAIT = 8.0  # never sleep longer than this for a Retry-After
_sleep = time.sleep  # patched in tests


MAX_BYTES = 128 * 1024 * 1024  # any single response kx reads (PDFs included)
MiB = 1024 * 1024


class ResponseTooLarge(httpx.ReadError):
    """A response passed the byte cap; kx stopped reading it."""


class DeadlineExceeded(httpx.ReadTimeout):
    """A response took longer than its total deadline (timeouts are per read)."""


class EncodingRefused(httpx.DecodingError):
    """A response used a content encoding kx does not decode itself (br, zstd,
    stacked encodings): refused rather than decoded without a size limit."""


# The deadline of the request this thread is sending (or reading the body of).
# The socket layer below bounds every connect, TLS handshake, read and write by
# what is left of it, so headers or a proxy's CONNECT reply dribbled one line
# at a time cannot outlast it (httpx timeouts are per operation).
_active = threading.local()


def _left(timeout: float | None, exc=httpcore.ReadTimeout) -> float | None:
    at = getattr(_active, "at", None)
    if at is None:
        return timeout
    left = at - time.monotonic()
    if left <= 0:
        raise exc("took too long in total")
    return left if timeout is None else min(timeout, left)


class _DeadlineStream(httpcore.NetworkStream):
    def __init__(self, inner: httpcore.NetworkStream):
        self.inner = inner

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self.inner.read(max_bytes, _left(timeout))

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self.inner.write(buffer, _left(timeout, httpcore.WriteTimeout))

    def close(self) -> None:
        self.inner.close()

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        return _DeadlineStream(self.inner.start_tls(ssl_context, server_hostname, _left(timeout, httpcore.ConnectTimeout)))

    def get_extra_info(self, info: str):
        return self.inner.get_extra_info(info)


class _DeadlineBackend(httpcore.NetworkBackend):
    def __init__(self, inner: httpcore.NetworkBackend):
        self.inner = inner

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        return _DeadlineStream(self.inner.connect_tcp(host, port, _left(timeout, httpcore.ConnectTimeout),
                                                      local_address, socket_options))

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        return _DeadlineStream(self.inner.connect_unix_socket(path, _left(timeout, httpcore.ConnectTimeout),
                                                              socket_options))

    def sleep(self, seconds: float) -> None:
        self.inner.sleep(seconds)


def _bound_sockets(t) -> None:
    """Put the socket layer of an httpx transport (its connection pool or proxy)
    under the active deadline. Transports without one (tests) are left alone."""
    pool = getattr(t, "_pool", None)
    backend = getattr(pool, "_network_backend", None)
    if backend is not None and not isinstance(backend, _DeadlineBackend):
        pool._network_backend = _DeadlineBackend(backend)


class _During:
    """Sets the active deadline for this thread while a block runs."""

    def __init__(self, at: float | None):
        self.at = at

    def __enter__(self):
        self.prev = getattr(_active, "at", None)
        _active.at = self.at

    def __exit__(self, *exc):
        _active.at = self.prev


_DECODERS = {"gzip": 16 + zlib.MAX_WBITS, "x-gzip": 16 + zlib.MAX_WBITS, "deflate": zlib.MAX_WBITS}


class _CappedStream(httpx.SyncByteStream):
    """Caps the DECODED size (and the raw size) of a response body, and a total
    deadline. kx decodes gzip/deflate itself with zlib's max_length, so a small
    compressed body cannot expand past max_bytes in memory or on disk."""

    def __init__(self, inner, request, max_bytes: int, deadline_at: float | None, encoding: str | None):
        self.inner, self.request, self.max_bytes, self.deadline_at = inner, request, max_bytes, deadline_at
        self.encoding = encoding

    def _check_time(self):
        if self.deadline_at is not None and time.monotonic() > self.deadline_at:
            raise DeadlineExceeded("took too long in total", request=self.request)

    def _too_large(self):
        return ResponseTooLarge(f"larger than {self.max_bytes // MiB} MiB", request=self.request)

    def __iter__(self):
        raw = out = 0
        d = None
        if self.encoding:
            wbits = _DECODERS[self.encoding]
            d = zlib.decompressobj(wbits)
        it = iter(self.inner)
        while True:
            try:
                with _During(self.deadline_at):
                    chunk = next(it)
            except StopIteration:
                break
            except httpx.TimeoutException:
                if self.deadline_at is not None and time.monotonic() >= self.deadline_at - 0.05:
                    raise DeadlineExceeded("took too long in total", request=self.request)
                raise
            raw += len(chunk)
            if raw > self.max_bytes:
                raise self._too_large()
            self._check_time()
            if d is None:
                out += len(chunk)
                if out > self.max_bytes:
                    raise self._too_large()
                yield chunk
                continue
            data = chunk
            while data:
                try:
                    piece = d.decompress(data, self.max_bytes - out + 1)
                except zlib.error as exc:
                    if self.encoding == "deflate" and out == 0 and raw == len(chunk):
                        d = zlib.decompressobj(-zlib.MAX_WBITS)  # raw deflate without a zlib header
                        piece = d.decompress(data, self.max_bytes - out + 1)
                    else:
                        raise httpx.DecodingError(f"bad {self.encoding} data ({exc})", request=self.request)
                out += len(piece)
                if out > self.max_bytes:
                    raise self._too_large()
                if piece:
                    yield piece
                data = d.unconsumed_tail
        if d is not None:
            piece = d.flush()
            out += len(piece)
            if out > self.max_bytes:
                raise self._too_large()
            if piece:
                yield piece

    def close(self):
        self.inner.close()


class CappedTransport(httpx.BaseTransport):
    """Wraps a transport: asks for gzip/deflate or nothing, refuses any other
    content encoding, decodes the body itself with a cap on the DECODED size
    (and the raw size), and enforces a total deadline from the request until
    the body is read. The deadline bounds every socket operation underneath
    (connect, a proxy's CONNECT reply, TLS, headers, body), so a server that
    dribbles its headers cannot outlast it. Each redirect hop and retry is its
    own request with its own deadline."""

    def __init__(self, inner: httpx.BaseTransport, max_bytes: int, deadline: float | None):
        self.inner, self.max_bytes, self.deadline = inner, max_bytes, deadline
        _bound_sockets(inner)

    def handle_request(self, request):
        start = time.monotonic()
        request.headers["Accept-Encoding"] = "gzip, deflate"
        deadline_at = start + self.deadline if self.deadline else None
        try:
            with _During(deadline_at):
                r = self.inner.handle_request(request)
        except httpx.TimeoutException:
            if deadline_at is not None and time.monotonic() >= deadline_at - 0.05:
                raise DeadlineExceeded("took too long in total", request=request)
            raise
        enc = (r.headers.get("content-encoding") or "").strip().lower()
        if enc in ("", "identity"):
            enc = None
        elif enc not in _DECODERS:
            r.close()
            raise EncodingRefused(f"content encoding {enc!r} is not accepted", request=request)
        if deadline_at is not None and time.monotonic() > deadline_at:
            r.close()
            raise DeadlineExceeded("took too long in total", request=request)
        # kx decodes the body itself, so httpx must not decode it again.
        headers = [(k, v) for k, v in r.headers.multi_items()
                   if k.lower() not in ("content-encoding", "content-length")]
        return httpx.Response(r.status_code, headers=headers, extensions=r.extensions, request=request,
                              stream=_CappedStream(r.stream, request, self.max_bytes, deadline_at, enc))

    def close(self):
        self.inner.close()


def cap(c: httpx.Client, max_bytes: int = MAX_BYTES, deadline: float | None = None) -> httpx.Client:
    """Put every transport of a client (the default one and any proxy mounts
    from the environment) behind CappedTransport."""
    c._transport = CappedTransport(c._transport, max_bytes, deadline)
    c._mounts = {k: (CappedTransport(v, max_bytes, deadline) if v is not None else None)
                 for k, v in c._mounts.items()}
    return c


class SourceError(Exception):
    """A public service could not answer. The message is safe to show."""

    def __init__(self, source: str, message: str, status: int | None = None):
        super().__init__(f"{source}: {message}")
        self.source = source
        self.status = status


class RateLimited(SourceError):
    pass


def client(headers: dict | None = None, timeout: httpx.Timeout | float | None = None,
           direct: bool = False, max_bytes: int = MAX_BYTES, deadline: float | None = None) -> httpx.Client:
    """direct=True (loopback KinetixAI endpoint): ignore the environment's proxy
    settings (httpx would otherwise send even localhost through HTTP_PROXY) and
    do not follow redirects, so the token and question never leave the machine."""
    h = {"User-Agent": UA}
    if headers:
        h.update(headers)
    return cap(httpx.Client(timeout=timeout or TIMEOUT, follow_redirects=not direct, headers=h,
                            trust_env=not direct), max_bytes, deadline)


def _retry_after(r: httpx.Response) -> float | None:
    raw = r.headers.get("retry-after")
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(raw).timestamp() - time.time())
            except (TypeError, ValueError):
                return None
    reset = r.headers.get("x-ratelimit-reset")
    if reset and r.headers.get("x-ratelimit-remaining") == "0":
        try:
            return max(0.0, float(reset) - time.time())
        except ValueError:
            return None
    return None


def _is_rate_limited(r: httpx.Response) -> bool:
    if r.status_code == 429:
        return True
    # GitHub signals an exhausted quota with 403 + remaining=0
    return r.status_code == 403 and r.headers.get("x-ratelimit-remaining") == "0"


def send_capped(c: httpx.Client, method: str, url: str, max_bytes: int, *, source: str,
                **kwargs: Any) -> httpx.Response:
    """Like c.request, but the body is streamed and the request aborted as soon
    as it passes max_bytes, so a huge answer is never held in memory."""
    req = c.build_request(method, url, **kwargs)
    r = c.send(req, stream=True)
    try:
        chunks, total = [], 0
        for chunk in r.iter_bytes():
            total += len(chunk)
            if total > max_bytes:
                raise SourceError(source, f"the answer is larger than {max_bytes // (1024 * 1024)} MiB; "
                                          "kx stopped reading it.")
            chunks.append(chunk)
    finally:
        r.close()
    # iter_bytes() already decompressed the body: drop the headers that describe the wire form
    headers = [(k, v) for k, v in r.headers.multi_items() if k.lower() not in ("content-encoding", "content-length",
                                                                              "transfer-encoding")]
    return httpx.Response(r.status_code, headers=headers, content=b"".join(chunks), request=req)


def request(
    c: httpx.Client,
    method: str,
    url: str,
    *,
    source: str,
    retries: int = 2,
    allow_404: bool = False,
    max_bytes: int | None = None,
    **kwargs: Any,
) -> httpx.Response | None:
    attempt = 0
    while True:
        try:
            r = (send_capped(c, method, url, max_bytes, source=source, **kwargs) if max_bytes
                 else c.request(method, url, **kwargs))
        except ResponseTooLarge as exc:
            raise SourceError(source, f"the answer is {exc}; kx stopped reading it.")
        except EncodingRefused as exc:
            raise SourceError(source, f"sent an answer kx will not decode ({exc}).")
        except DeadlineExceeded:  # a total deadline is not retried
            raise SourceError(source, "timed out (took too long in total).")
        except httpx.TimeoutException:
            if attempt < retries:
                attempt += 1
                _sleep(0.5 * attempt)
                continue
            raise SourceError(source, "timed out. Try again, or check your connection.")
        except httpx.HTTPError as exc:
            raise SourceError(source, f"unreachable ({exc.__class__.__name__}). Check your connection or proxy.")
        if _is_rate_limited(r) or r.status_code in (502, 503, 504):
            wait = _retry_after(r)
            wait = 1.0 * (attempt + 1) if wait is None else wait
            if attempt < retries and wait <= MAX_WAIT:
                attempt += 1
                _sleep(wait)
                continue
            if _is_rate_limited(r):
                hint = f" Try again in about {int(wait) + 1}s." if wait else ""
                raise RateLimited(source, "rate limit reached." + hint, r.status_code)
            raise SourceError(source, f"temporarily unavailable ({r.status_code}).", r.status_code)
        if r.status_code == 404 and allow_404:
            return None
        if r.status_code >= 400:
            raise SourceError(source, f"returned HTTP {r.status_code}.", r.status_code)
        return r


def get_json(c: httpx.Client, url: str, *, source: str, allow_404: bool = False, **kwargs: Any) -> Any:
    r = request(c, "GET", url, source=source, allow_404=allow_404, **kwargs)
    if r is None:
        return None
    try:
        return r.json()
    except ValueError:
        raise SourceError(source, "sent a response that is not JSON.")
