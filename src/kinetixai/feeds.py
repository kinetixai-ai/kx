"""KinetixAI data feeds: the dated, sourced catalogues the website publishes
for kx at <endpoint>/data/v1/<kind>.json (papers, venues, primers, atlas).

Every feed has the same envelope ("kx/v1"): when it was generated, when its
data was fetched from the original source (as_of), how often it refreshes,
and the sources themselves. kx shows that date with every answer.

Reliability rules:
  - A local copy is kept per endpoint. Within FRESH_SECONDS it is used without
    asking the server; after that kx revalidates with If-None-Match (a 304
    costs almost nothing).
  - If the site cannot be reached, the last copy is used and marked stale, so
    kx keeps working offline and on bad networks instead of failing.
  - A feed in a newer schema than kx understands is never half-read: kx says
    which version to upgrade to.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from . import __version__, config, net

SCHEMA_MAJOR = "kx/v1"
KINDS = ("papers", "venues", "primers", "atlas", "index")
FRESH_SECONDS = 600  # same as the site's Cache-Control max-age
SOURCE = "KinetixAI"


class FeedError(net.SourceError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(SOURCE, message, status)


def _now() -> float:
    return time.time()


def cache_dir(endpoint: str | None = None) -> Path:
    ep = (endpoint or config.get("endpoint")).rstrip("/")
    host = urlsplit(ep).netloc or "default"
    tag = hashlib.sha256(ep.encode()).hexdigest()[:8]
    return config.data_dir() / "cache" / "feeds" / f"{host.replace(':', '_')}-{tag}"


def _paths(kind: str, endpoint: str) -> tuple[Path, Path]:
    d = cache_dir(endpoint)
    return d / f"{kind}.json", d / f"{kind}.meta.json"


def _read_cache(kind: str, endpoint: str) -> tuple[dict | None, dict]:
    body, meta = _paths(kind, endpoint)
    try:
        data = json.loads(body.read_text(encoding="utf-8"))
        info = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
        return (data if isinstance(data, dict) else None), (info if isinstance(info, dict) else {})
    except (OSError, ValueError):
        return None, {}


def _write_cache(kind: str, endpoint: str, text: str, etag: str | None) -> None:
    body, meta = _paths(kind, endpoint)
    config.write_text_atomic(body, text)
    config.write_text_atomic(meta, json.dumps({"etag": etag, "saved_at": _now(), "kx": __version__}))


def _touch(kind: str, endpoint: str, info: dict) -> None:
    _, meta = _paths(kind, endpoint)
    info = dict(info, saved_at=_now())
    config.write_text_atomic(meta, json.dumps(info))


def _check(kind: str, data) -> dict:
    if not isinstance(data, dict) or not str(data.get("schema", "")).startswith("kx/"):
        raise FeedError(f"the {kind} feed is not in a format kx understands.")
    if data["schema"] != SCHEMA_MAJOR:
        raise FeedError(
            f"the {kind} feed uses {data['schema']}, newer than this kx ({__version__}) understands. "
            "Upgrade: pipx upgrade kinetixai")
    if kind != "index" and not isinstance(data.get("data"), list):
        raise FeedError(f"the {kind} feed has no data list.")
    return data


def parse_time(raw) -> datetime | None:
    """ISO timestamp or date -> aware UTC datetime, or None."""
    if not raw:
        return None
    s = str(raw).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        try:
            dt = datetime.strptime(s[:10], "%Y-%m-%d")
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def freshness(feed: dict, now: datetime | None = None) -> dict:
    """{as_of, age_hours, stale} for the data in a feed (not the file)."""
    now = now or datetime.now(timezone.utc)
    as_of = parse_time(feed.get("as_of"))
    age = (now - as_of).total_seconds() / 3600 if as_of else None
    every = feed.get("refresh_hours")
    stale = bool(every and age is not None and age > 2 * float(every) + 1)
    return {"as_of": as_of.isoformat(timespec="minutes") if as_of else None,
            "age_hours": round(age, 1) if age is not None else None, "stale": stale}


def get(kind: str, *, endpoint: str | None = None, offline: bool = False, refresh: bool = False,
        client: httpx.Client | None = None) -> dict:
    """The feed as a dict, plus a `_kx` block saying where it came from:
    {"url", "cached": bool, "offline": bool, "fetched_at", "freshness"}."""
    if kind not in KINDS:
        raise ValueError(f"unknown feed {kind!r}")
    if endpoint is None:
        # Same rule as every kx call to KinetixAI: when the endpoint the user configured, or the
        # whole settings file, was refused, say so; never fall back to the public site silently.
        # A valid KINETIXAI_ENDPOINT still wins (it was set on purpose for this run).
        refused = config.endpoint_refusal()
        if not refused and config.refusal() and not os.environ.get("KINETIXAI_ENDPOINT"):
            refused = config.refusal()
        if refused:
            raise FeedError(f"{refused}, so kx will not guess which KinetixAI endpoint to read the "
                            f"{kind} feed from. Fix it with `kx config set endpoint`.")
    ep = (endpoint or config.get("endpoint")).rstrip("/")
    url = f"{ep}/data/v1/{kind}.json"
    cached, info = _read_cache(kind, ep)

    def done(data: dict, *, from_cache: bool, was_offline: bool, note: str | None = None) -> dict:
        out = dict(_check(kind, data))
        out["_kx"] = {"url": url, "cached": from_cache, "offline": was_offline, "note": note,
                      "saved_at": info.get("saved_at") if from_cache else _now(),
                      "freshness": freshness(out)}
        return out

    if cached is not None and (offline or (not refresh and _now() - float(info.get("saved_at") or 0) < FRESH_SECONDS)):
        return done(cached, from_cache=True, was_offline=offline)
    if offline:
        raise FeedError(f"no saved copy of the {kind} feed yet. Run it once online.")

    own = client is None
    from .urls import is_loopback
    # A loopback (development) endpoint is reached directly, never through a proxy.
    c = client or net.client(headers={"Accept": "application/json"}, direct=is_loopback(ep))
    try:
        headers = {"If-None-Match": info["etag"]} if (cached is not None and info.get("etag")) else {}
        try:
            r = net.request(c, "GET", url, source=SOURCE, allow_404=True, headers=headers)
        except net.SourceError as exc:
            if cached is not None:
                return done(cached, from_cache=True, was_offline=True,
                            note=f"{str(exc).rstrip('.')}. Showing the copy saved on this machine.")
            raise
        if r is None:
            raise FeedError(
                f"{url} was not found. This feature needs the current kinetixai.ai; "
                "check your endpoint with `kx config get endpoint`.", 404)
        if r.status_code == 304 and cached is not None:
            _touch(kind, ep, info)
            return done(cached, from_cache=True, was_offline=False)
        try:
            data = r.json()
        except ValueError:
            raise FeedError(f"the {kind} feed is not valid JSON.")
        _check(kind, data)
        _write_cache(kind, ep, r.text, r.headers.get("etag"))
        info = {"saved_at": _now()}
        return done(data, from_cache=False, was_offline=False)
    finally:
        if own:
            c.close()


def min_cli_warning(index: dict) -> str | None:
    need = str(index.get("min_cli") or "")
    if need and _ver(__version__) < _ver(need):
        return (f"kinetixai.ai now needs kx {need} or newer for every feature (you have {__version__}). "
                "Upgrade: pipx upgrade kinetixai")
    return None


def _ver(v: str) -> tuple:
    out = []
    for part in v.split("."):
        num = "".join(ch for ch in part if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out + [0] * (3 - len(out)))


def status(endpoint: str | None = None) -> list[dict]:
    """What is cached for each feed (for kx cache and kx diagnostics). No network."""
    ep = (endpoint or config.get("endpoint")).rstrip("/")
    out = []
    for kind in KINDS:
        data, info = _read_cache(kind, ep)
        if data is None:
            out.append({"feed": kind, "cached": False})
            continue
        f = freshness(data)
        saved = info.get("saved_at")
        out.append({"feed": kind, "cached": True, "as_of": f["as_of"], "age_hours": f["age_hours"],
                    "stale": f["stale"], "count": data.get("count"),
                    "saved_at": datetime.fromtimestamp(saved, timezone.utc).isoformat(timespec="minutes") if saved else None})
    return out


def clear(endpoint: str | None = None, everything: bool = False) -> int:
    """Delete cached feeds. Returns how many files went."""
    root = config.data_dir() / "cache" / "feeds"
    target = root if everything else cache_dir(endpoint)
    n = 0
    if target.is_dir():
        for p in sorted(target.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
                n += 1
            else:
                try:
                    p.rmdir()
                except OSError:
                    pass
        try:
            target.rmdir()
        except OSError:
            pass
    return n


def env_offline() -> bool:
    return os.environ.get("KX_OFFLINE", "").strip().lower() in ("1", "true", "yes")
