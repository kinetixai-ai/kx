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


def _require_https(ep: str) -> None:
    """Feeds come from https, or from a loopback endpoint in development: never plain http over a
    network, where anyone on the path could change the links and text agents are given."""
    from .urls import is_loopback
    if not str(ep).lower().startswith("https://") and not is_loopback(ep):
        raise FeedError(f"{config.redact_url(ep)} is not https, so kx will not read feeds from it. "
                        "Use an https endpoint (kx config set endpoint https://kinetixai.ai).")


CACHE_CAP = 16 * 1024 * 1024
# A feed download is small: it must finish in this many seconds in total, however slowly a server
# drips bytes.
FEED_DEADLINE = 60.0


def _origin(url) -> tuple:
    u = httpx.URL(str(url))
    return (u.scheme, u.host, u.port)


def _feed_client(ep: str, max_bytes: int | None = None) -> httpx.Client:
    """The client feeds are fetched with: direct (no proxy) for a loopback endpoint, a total deadline,
    and every request, redirects included, kept to the endpoint's own scheme, host and port, so a
    redirect can never take kx to another site or down to plain http."""
    from .urls import is_loopback
    home = _origin(ep)

    def same_site(request: httpx.Request) -> None:
        if _origin(request.url) != home:
            raise net.SourceError(SOURCE, f"the feed tried to move to another address ({request.url.scheme}://"
                                          f"{request.url.host}); kx does not follow it.")

    c = net.client(headers={"Accept": "application/json"}, direct=is_loopback(ep), deadline=FEED_DEADLINE,
                   **({"max_bytes": max_bytes} if max_bytes else {}))
    c.event_hooks = {"request": [same_site], "response": list(c.event_hooks.get("response", []))}
    return c


def _read_cache(kind: str, endpoint: str) -> tuple[dict | None, dict]:
    body, meta = _paths(kind, endpoint)
    try:
        # Through the same checks as kx's other private files: no symlink, owner only, size cap.
        raw = config.read_private_bytes(body, CACHE_CAP)
        if raw is None:
            return None, {}
        data = json.loads(raw.decode("utf-8"))
        mraw = config.read_private_bytes(meta, 1024 * 1024)
        info = json.loads(mraw.decode("utf-8")) if mraw else {}
        return (data if isinstance(data, dict) else None), (info if isinstance(info, dict) else {})
    except (OSError, ValueError, config.UnsafeFile):
        return None, {}


def _write_cache(kind: str, endpoint: str, text: str, etag: str | None) -> None:
    body, meta = _paths(kind, endpoint)
    config.write_text_atomic(body, text, private=True)
    config.write_text_atomic(meta, json.dumps({"etag": etag, "saved_at": _now(), "kx": __version__}), private=True)


def _touch(kind: str, endpoint: str, info: dict) -> None:
    _, meta = _paths(kind, endpoint)
    info = dict(info, saved_at=_now())
    config.write_text_atomic(meta, json.dumps(info), private=True)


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
    block = feed.get("refresh") if isinstance(feed.get("refresh"), dict) else None
    if block and block.get("status"):  # the site's own, truthful status wins
        stale = block["status"] in LAGGING
    else:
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
    _require_https(ep)
    c = client or _feed_client(ep)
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


# ── Live research data (/api/research/*) ─────────────────────────────────
#
# The /data/v1 feeds are the copy the site was built with. The site's research
# refresh keeps a newer verified snapshot between deploys and reports, for
# each feed, a truthful refresh status. These endpoints are public and
# read-only; they never start a refresh. Older sites do not have them, so a
# missing or failing endpoint is never an error here: kx keeps the build copy.

LIVE_PATHS = {"feed": "/api/research/feed", "conferences": "/api/research/conferences",
              "status": "/api/research/status"}
LIVE_SECONDS = 300  # the site's Cache-Control max-age for feed and conferences
STATUS_LABELS = {
    "up_to_date": "up to date",
    "update_delayed": "update delayed",
    "using_last_verified_snapshot": "showing the last verified update",
    "source_temporarily_unavailable": "source temporarily unavailable",
}
LAGGING = {"update_delayed", "source_temporarily_unavailable"}


def research(which: str, *, endpoint: str | None = None, offline: bool = False, refresh: bool = False,
             client: httpx.Client | None = None, required: bool = False) -> dict | None:
    """GET /api/research/<which> with a short local cache. None when the site
    does not have it or cannot be reached (unless required=True)."""
    path = LIVE_PATHS[which]
    ep = (endpoint or config.get("endpoint")).rstrip("/")
    key = f"live-{which}"
    cached, info = _read_cache(key, ep)
    fresh = _now() - float(info.get("saved_at") or 0) < LIVE_SECONDS
    if cached is not None and (offline or (fresh and not refresh)):
        if cached.get("_absent"):
            if required:
                raise FeedError(f"{ep}{path} was not found. This needs the current kinetixai.ai.", 404)
            return None
        return dict(cached, _kx={"url": ep + path, "cached": True, "offline": offline})
    if offline:
        if required:
            raise FeedError("no saved copy of the research status yet. Run it once online.")
        return None
    own = client is None
    _require_https(ep)
    c = client or _feed_client(ep)
    try:
        try:
            r = net.request(c, "GET", ep + path, source=SOURCE, allow_404=True, retries=1)
        except net.SourceError:
            if cached is not None and not cached.get("_absent"):
                return dict(cached, _kx={"url": ep + path, "cached": True, "offline": True})
            if required:
                raise
            return None
        if r is None:
            _write_cache(key, ep, json.dumps({"_absent": True}), None)
            if required:
                raise FeedError(f"{ep}{path} was not found. This needs the current kinetixai.ai.", 404)
            return None
        try:
            data = r.json()
        except ValueError:
            data = None
        if not isinstance(data, dict) or data.get("ok") is False:
            if required:
                raise FeedError(f"{ep}{path} did not return research data.")
            return None
        _write_cache(key, ep, r.text, None)
        return dict(data, _kx={"url": ep + path, "cached": False, "offline": False})
    finally:
        if own:
            c.close()


def _newer(a, b) -> bool:
    ta, tb = parse_time(a), parse_time(b)
    return bool(ta and (tb is None or ta > tb))


def _live_sources(live: dict) -> list[dict]:
    at = live.get("fetched_at")
    out = []
    for s in live.get("provenance") or live.get("sources") or []:
        if isinstance(s, dict) and s.get("name"):
            out.append({"name": s["name"], "url": s.get("site") or s.get("url"), "fetched_at": at})
    return out


def with_live(feed: dict, *, offline: bool = False, refresh: bool = False,
              client: httpx.Client | None = None) -> dict:
    """The build copy of the papers or venues feed, updated from the site's
    latest verified snapshot when that is newer, with the site's refresh
    status attached as feed["refresh"]."""
    kind = feed.get("kind")
    which = {"papers": "feed", "venues": "conferences"}.get(kind)
    if not which:
        return feed
    live = research(which, offline=offline, refresh=refresh, client=client)
    if not live:
        return feed
    out = dict(feed)
    block = live.get("refresh") if isinstance(live.get("refresh"), dict) else None
    if block:
        out["refresh"] = {k: block.get(k) for k in ("status", "data_fetched_at", "last_success_at",
                                                     "last_attempt_at", "refreshing", "every_hours",
                                                     "delayed_after_hours")}
        if block.get("every_hours"):
            out["refresh_hours"] = block["every_hours"]
    if live.get("origin") == "snapshot" and _newer(live.get("fetched_at"), feed.get("as_of")):
        if kind == "papers" and live.get("papers"):
            out.update(_papers_from_live(feed, live))
        elif kind == "venues" and live.get("venues"):
            out.update(_venues_from_live(feed, live))
    meta = dict(out.get("_kx") or {})
    meta["live_url"] = (live.get("_kx") or {}).get("url")
    meta["freshness"] = freshness(out)
    out["_kx"] = meta
    return out


def _papers_from_live(feed: dict, live: dict) -> dict:
    labels = {c.get("id"): c.get("label") for c in live.get("categories") or [] if isinstance(c, dict)}
    labels = {**{a["id"]: a.get("label") for a in feed.get("areas") or []}, **labels}
    rows, counts = [], {}
    for p in live["papers"]:
        if not isinstance(p, dict) or not p.get("id") or not p.get("title"):
            continue
        area = p.get("category") or ""
        counts[area] = counts.get(area, 0) + 1
        rows.append({"arxiv_id": p["id"], "title": p["title"], "authors": p.get("authors") or "",
                     "org": p.get("org"), "abstract": p.get("abstract") or "", "published": p.get("published"),
                     "area": area, "area_label": labels.get(area) or area,
                     "upvotes": p.get("upvotes") or 0, "github_stars": p.get("github_stars") or 0,
                     "arxiv_url": p.get("arxiv_url") or f"https://arxiv.org/abs/{p['id']}", "hf_url": p.get("hf_url")})
    areas = [dict(a, count=counts.get(a["id"], 0)) for a in feed.get("areas") or []]
    known = {a["id"] for a in areas}
    areas += [{"id": k, "label": labels.get(k) or k, "desc": "", "count": n} for k, n in counts.items() if k and k not in known]
    return {"data": rows, "count": len(rows), "areas": areas, "as_of": live["fetched_at"],
            "sources": _live_sources(live) or feed.get("sources")}


def _venues_from_live(feed: dict, live: dict) -> dict:
    by_id = {v.get("id"): v for v in live["venues"] if isinstance(v, dict)}
    srcs = _live_sources(live)
    label = ", ".join(s["name"] for s in srcs) or None
    rows = []
    for v in feed["data"]:
        lv = by_id.get(v.get("id"))
        if lv and lv.get("deadline_at"):
            old = v.get("next") or {}
            same = old.get("submission_at") == lv["deadline_at"]
            nxt = dict(old, submission=lv.get("deadline"), submission_at=lv["deadline_at"],
                       timezone=lv.get("tz") or old.get("timezone"), cfp_url=lv.get("cfp") or old.get("cfp_url"),
                       location=lv.get("where") or old.get("location"), title=lv.get("title") or old.get("title"))
            if not same:
                nxt.update(source=label or old.get("source"), source_url=None)
            v = dict(v, next=nxt)
        rows.append(v)
    return {"data": rows, "count": len(rows), "dated": sum(1 for v in rows if v.get("next")),
            "as_of": live["fetched_at"], "sources": srcs or feed.get("sources")}
