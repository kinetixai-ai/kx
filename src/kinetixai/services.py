"""The operations behind both the CLI and the MCP server.

Every function takes plain arguments, returns plain JSON-able dicts and
never prints, so the same code serves `kx ... --json` and MCP tool calls.
Failures of one public source become warnings rather than errors.
"""
from __future__ import annotations

import httpx

from . import library, net
from .models import Repo
from .rag import index as rag_index
from .resolve import arxiv_id, base_id, resolve
from .sources import aggregate, github, huggingface


def _client(c: httpx.Client | None) -> tuple[httpx.Client, bool]:
    return (c, False) if c is not None else (net.client(), True)


def search_papers(query: str, limit: int = 10, sources: list[str] | None = None,
                  client: httpx.Client | None = None) -> dict:
    c, own = _client(client)
    try:
        papers, warnings = aggregate.search(query, limit, c, sources)
    finally:
        if own:
            c.close()
    return {"query": query, "papers": [p.to_dict() for p in papers], "warnings": warnings}


def get_paper(ident: str, client: httpx.Client | None = None) -> dict | None:
    c, own = _client(client)
    try:
        p = resolve(ident, c)
    finally:
        if own:
            c.close()
    return p.to_dict() if p else None


def find_code(paper: str, limit: int = 10, client: httpx.Client | None = None) -> dict:
    """Implementations of a paper: the authors' repo from its Hugging Face
    paper page, then GitHub repos that mention the arXiv id, by stars."""
    c, own = _client(client)
    warnings: list[str] = []
    repos: dict[str, Repo] = {}
    info = None
    aid = arxiv_id(paper)
    try:
        if aid:
            bid = base_id(aid)
            hf = None
            try:
                hf = huggingface.paper(bid, c)
            except net.SourceError as exc:
                warnings.append(str(exc))
            if hf:
                info = {"arxiv_id": bid, "title": hf.get("title"), "upvotes": hf.get("upvotes"),
                        "hf_url": f"https://huggingface.co/papers/{bid}"}
                name = github.parse_repo_url(hf.get("githubRepo") or "")
                if name:
                    repos[name.lower()] = Repo(name=name, url=f"https://github.com/{name}",
                                               stars=hf.get("githubStars"), source="Hugging Face", official=True)
        found = []
        try:
            found = (github.search_for_arxiv(base_id(aid), limit, c) if aid
                     else github.search_repos(paper, limit, c))
        except net.SourceError as exc:
            warnings.append(str(exc))
        for r in found:
            key = r.name.lower()
            if key in repos:  # GitHub has fresher stars and details for the official repo
                r.official = repos[key].official
            repos[key] = r
    finally:
        if own:
            c.close()
    ordered = sorted(repos.values(), key=lambda r: (not r.official, -(r.stars or 0)))[:limit]
    return {"query": paper, "arxiv_id": base_id(aid) if aid else None, "paper": info,
            "repos": [r.to_dict() for r in ordered], "warnings": warnings}


def _hub(kind: str, query: str, limit: int, sort: str, task: str | None, client: httpx.Client | None) -> dict:
    c, own = _client(client)
    warnings: list[str] = []
    items = []
    aid = arxiv_id(query)
    try:
        if kind == "model":
            items = (huggingface.models_for_arxiv(base_id(aid), limit, c, sort) if aid
                     else huggingface.search_models(query, limit, c, sort, task))
        else:
            items = (huggingface.datasets_for_arxiv(base_id(aid), limit, c, sort) if aid
                     else huggingface.search_datasets(query, limit, c, sort))
    except net.SourceError as exc:
        warnings.append(str(exc))
    finally:
        if own:
            c.close()
    key = "models" if kind == "model" else "datasets"
    return {"query": query, "arxiv_id": base_id(aid) if aid else None,
            key: [i.to_dict() for i in items], "warnings": warnings}


def find_models(query: str, limit: int = 10, sort: str = "downloads", task: str | None = None,
                client: httpx.Client | None = None) -> dict:
    return _hub("model", query, limit, sort, task, client)


def find_datasets(query: str, limit: int = 10, sort: str = "downloads",
                  client: httpx.Client | None = None) -> dict:
    return _hub("dataset", query, limit, sort, None, client)


def library_search(query: str, limit: int = 10) -> dict:
    hits = library.search(query, limit)
    return {"query": query, "papers": hits, "total": len(library.load())}


def rag_ask(question: str, k: int = 5, llm: bool = True, model: str | None = None,
            confined: bool = False) -> dict:
    return rag_index.ask(question, k=k, llm=llm, model=model, confined=confined)


# ── KinetixAI feeds: Research Radar, venues, Primers, Atlas ──────────────
# Every result carries the feed's dates and sources so the CLI and MCP can
# say how old an answer is and where it came from.

def _env(feed: dict, rows: list, **extra) -> dict:
    meta = feed.get("_kx") or {}
    out = {
        "schema": feed.get("schema"), "kind": feed.get("kind"),
        "as_of": feed.get("as_of"), "generated_at": feed.get("generated_at"),
        "refresh_hours": feed.get("refresh_hours"), "sources": feed.get("sources") or [],
        "freshness": meta.get("freshness"), "cached": meta.get("cached", False),
        "offline": meta.get("offline", False), "note": meta.get("note"),
        "feed_url": meta.get("url"), "page": feed.get("page"),
    }
    if feed.get("refresh"):
        out["refresh"] = feed["refresh"]
    out.update(extra)
    out["count"] = len(rows)
    out["data"] = rows
    return out


def _words(q: str | None) -> list[str]:
    return [w for w in (q or "").lower().split() if w]


def _hit(words: list[str], *fields) -> bool:
    text = " ".join(str(f) for f in fields if f).lower()
    return all(w in text for w in words)


def trending(area: str | None = None, query: str | None = None, limit: int = 20, *,
             offline: bool = False, refresh: bool = False) -> dict:
    from . import feeds
    feed = feeds.with_live(feeds.get("papers", offline=offline, refresh=refresh), offline=offline, refresh=refresh)
    areas = feed.get("areas") or []
    if area:
        ids = {a["id"] for a in areas}
        if area not in ids:
            raise ValueError(f"unknown area {area!r}. Areas: {', '.join(a['id'] for a in areas)}")
    words = _words(query)
    rows = [p for p in feed["data"]
            if (not area or p.get("area") == area) and _hit(words, p.get("title"), p.get("abstract"), p.get("authors"))]
    return _env(feed, rows[:limit], areas=areas, filters={"area": area, "query": query, "limit": limit})


def radar_areas(*, offline: bool = False, refresh: bool = False) -> dict:
    from . import feeds
    feed = feeds.with_live(feeds.get("papers", offline=offline, refresh=refresh), offline=offline, refresh=refresh)
    return _env(feed, feed.get("areas") or [])


def _deadline(v: dict, now) -> dict:
    from . import feeds
    nxt = v.get("next") or None
    out = dict(v)
    if not nxt:
        out["status"], out["days_left"] = "no date yet", None
        return out
    due = feeds.parse_time(nxt.get("submission_at") or nxt.get("submission"))
    if due is None:
        out["status"], out["days_left"] = "no date yet", None
        return out
    secs = (due - now).total_seconds()
    out["days_left"] = int(secs // 86400) if secs >= 0 else -int((-secs) // 86400) - 1
    out["status"] = "open" if secs >= 0 else "passed"
    return out


def venues(query: str | None = None, tag: str | None = None, rank: str | None = None,
           within_days: int | None = None, include_passed: bool = False, dated_only: bool = False,
           limit: int = 50, now=None, *, offline: bool = False, refresh: bool = False) -> dict:
    from datetime import datetime, timezone
    from . import feeds
    now = now or datetime.now(timezone.utc)
    feed = feeds.with_live(feeds.get("venues", offline=offline, refresh=refresh), offline=offline, refresh=refresh)
    words = _words(query)
    rows = []
    for v in feed["data"]:
        if rank and (v.get("rank") or "").lower() != rank.lower():
            continue
        if tag and not any(tag.lower() in (t or "").lower() for t in v.get("tags") or []):
            continue
        if words and not _hit(words, v.get("acronym"), v.get("name"), " ".join(v.get("tags") or [])):
            continue
        d = _deadline(v, now)
        if d["status"] == "passed" and not include_passed:
            continue
        if (dated_only or within_days is not None) and d["status"] != "open":
            continue
        if within_days is not None and d["days_left"] > within_days:
            continue
        rows.append(d)
    rows.sort(key=lambda r: (r["status"] != "open", r["days_left"] if r["days_left"] is not None else 10 ** 6,
                             r.get("acronym") or ""))
    return _env(feed, rows[:limit], now=now.isoformat(timespec="minutes"),
                filters={"query": query, "tag": tag, "rank": rank, "within_days": within_days})


def venue(ident: str, now=None, *, offline: bool = False, refresh: bool = False) -> dict:
    from datetime import datetime, timezone
    from . import feeds
    now = now or datetime.now(timezone.utc)
    feed = feeds.with_live(feeds.get("venues", offline=offline, refresh=refresh), offline=offline, refresh=refresh)
    key = (ident or "").strip().lower()
    hits = [v for v in feed["data"] if key in ((v.get("id") or "").lower(), (v.get("acronym") or "").lower())]
    return _env(feed, [_deadline(v, now) for v in hits], now=now.isoformat(timespec="minutes"))


def catalogue(kind: str, query: str | None = None, group: str | None = None, level: str | None = None,
              *, offline: bool = False, refresh: bool = False) -> dict:
    """kind: primers | atlas. group: a Primer category or an Atlas track."""
    from . import feeds
    feed = feeds.get(kind, offline=offline, refresh=refresh)
    gkey = "category" if kind == "primers" else "track"
    words = _words(query)
    rows = [i for i in feed["data"]
            if (not group or (i.get(gkey) or "").lower() == group.lower())
            and (not level or (i.get("level") or "").lower() == level.lower())
            and _hit(words, i.get("title"), i.get("subtitle"), i.get("blurb"), " ".join(i.get("tags") or []))]
    extra = {"tracks": feed.get("tracks")} if kind == "atlas" else {}
    if kind == "atlas" and feed.get("atlas_pass"):
        extra["atlas_pass"] = feed["atlas_pass"]
    return _env(feed, rows, filters={"query": query, gkey: group, "level": level}, **extra)


def catalogue_item(kind: str, slug: str, *, offline: bool = False, refresh: bool = False) -> dict:
    from . import feeds
    feed = feeds.get(kind, offline=offline, refresh=refresh)
    rows = [i for i in feed["data"] if (i.get("slug") or "").lower() == (slug or "").strip().lower()]
    return _env(feed, rows)


def find_researchers(query: str, limit: int = 10, client: httpx.Client | None = None) -> dict:
    from datetime import datetime, timezone
    from .sources import openalex
    c, own = _client(client)
    try:
        people = openalex.find_authors(query, limit, c)
    finally:
        if own:
            c.close()
    return {"query": query, "researchers": [p.to_dict() for p in people], "source": "OpenAlex",
            "source_url": "https://openalex.org", "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "warnings": []}


def researcher_works(ident: str, limit: int = 10, client: httpx.Client | None = None) -> dict:
    """Recent works for an OpenAlex author id or ORCID iD (resolved through OpenAlex)."""
    from datetime import datetime, timezone
    from .sources import openalex
    c, own = _client(client)
    try:
        oid = openalex.author_id_of(ident)
        person = None
        if not oid:
            found = openalex.find_authors(ident, 1, c)
            person = found[0] if found else None
            oid = person.openalex_id if person else None
        works = openalex.author_works(oid, limit, c) if oid else []
    finally:
        if own:
            c.close()
    return {"query": ident, "researcher": person.to_dict() if person else ({"openalex_id": oid} if oid else None),
            "works": [w.to_dict() for w in works], "source": "OpenAlex", "source_url": "https://openalex.org",
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "warnings": []}


def research_status(*, offline: bool = False, refresh: bool = False) -> dict:
    """The site's own refresh status for the Research Radar and the conference
    deadlines (GET /api/research/status): never computed or guessed by kx."""
    from . import feeds
    data = feeds.research("status", offline=offline, refresh=refresh, required=True)
    rows = []
    for name, key in (("Research Radar", "papers"), ("Conference deadlines", "conferences")):
        b = data.get(key) if isinstance(data.get(key), dict) else {}
        rows.append({"feed": key, "name": name, "status": b.get("status"),
                     "label": feeds.STATUS_LABELS.get(b.get("status") or "", b.get("status") or "unknown"),
                     "data_fetched_at": b.get("data_fetched_at"), "last_success_at": b.get("last_success_at"),
                     "last_attempt_at": b.get("last_attempt_at"), "last_outcome": b.get("last_outcome"),
                     "refreshing": bool(b.get("refreshing")), "next_check_after": b.get("next_check_after"),
                     "every_hours": b.get("every_hours"), "delayed_after_hours": b.get("delayed_after_hours"),
                     "sources": [{"name": s.get("name"), "url": s.get("site") or s.get("url")}
                                 for s in b.get("provenance") or [] if isinstance(s, dict)]})
    meta = data.get("_kx") or {}
    return {"schema": "kx/v1", "kind": "research-status", "url": meta.get("url"),
            "cached": meta.get("cached", False), "offline": meta.get("offline", False), "feeds": rows,
            "live_search": data.get("live_search")}


def grounding_of(data: dict, asked: str) -> str | None:
    """What an explainer brief says it was written from, only when the endpoint returned the paper that
    was asked for and says so: "arXiv abstract", or None (the brief is then marked as not checked)."""
    got = str((data or {}).get("arxivId") or "").split("v")[0]
    if got != str(asked).split("v")[0]:
        return None
    return "arXiv abstract" if (data or {}).get("grounding") in (None, "abstract") else None
