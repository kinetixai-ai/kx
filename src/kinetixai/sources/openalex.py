"""OpenAlex works search."""
from __future__ import annotations

import os
import re

import httpx

from .. import net
from ..models import Paper, Researcher

API = "https://api.openalex.org/works"


def search(query: str, limit: int, client: httpx.Client) -> list[Paper]:
    r = client.get(API, params={"search": query, "per-page": limit})
    r.raise_for_status()
    data = r.json()
    return [_paper(w) for w in data.get("results", [])]


def _paper(w: dict) -> Paper:
    authors = [
        (a.get("author") or {}).get("display_name", "")
        for a in (w.get("authorships") or [])
    ]
    loc = w.get("primary_location") or {}
    source = loc.get("source") or {}
    doi = (w.get("doi") or "").replace("https://doi.org/", "") or None
    return Paper(
        title=w.get("display_name") or "",
        authors=authors,
        year=w.get("publication_year"),
        venue=source.get("display_name") or None,
        url=w.get("id") or None,
        doi=doi,
        pdf_url=(loc.get("pdf_url") or None),
        citations=w.get("cited_by_count"),
        source="OpenAlex",
        abstract=_abstract(w.get("abstract_inverted_index")),
    )


def _abstract(inv: dict | None) -> str | None:
    """OpenAlex ships abstracts as {word: [positions]}; put the words back in order."""
    if not inv:
        return None
    slots: dict[int, str] = {}
    for word, positions in inv.items():
        for pos in positions or []:
            slots[int(pos)] = word
    return " ".join(slots[i] for i in sorted(slots)) or None


# ── Researchers (OpenAlex authors) ───────────────────────────────────────
# ORCID iDs are looked up through OpenAlex, which records them for authors,
# rather than through the ORCID Public API.

AUTHORS = "https://api.openalex.org/authors"
ORCID_RE = re.compile(r"^(?:https?://orcid\.org/)?(\d{4}-\d{4}-\d{4}-\d{3}[\dX])/?$", re.I)
AUTHOR_ID_RE = re.compile(r"^(?:https?://openalex\.org/)?(A\d{4,12})$", re.I)


def orcid_of(q: str) -> str | None:
    m = ORCID_RE.match((q or "").strip())
    return m.group(1).upper() if m else None


def author_id_of(q: str) -> str | None:
    m = AUTHOR_ID_RE.match((q or "").strip())
    return m.group(1).upper() if m else None


def _params(**kw) -> dict:
    key = os.environ.get("OPENALEX_API_KEY")
    return {**kw, **({"api_key": key} if key else {})}


def _researcher(a: dict) -> Researcher:
    orcid = (a.get("orcid") or "").replace("https://orcid.org/", "") or None
    insts = a.get("last_known_institutions") or []
    stats = a.get("summary_stats") or {}
    topics = [t.get("display_name") for t in (a.get("topics") or [])[:5] if t.get("display_name")]
    oid = (a.get("id") or "").replace("https://openalex.org/", "") or None
    return Researcher(
        name=a.get("display_name") or (orcid or "Unknown"),
        orcid=orcid,
        affiliation=(insts[0].get("display_name") if insts else None),
        url=a.get("id") or None,
        source="OpenAlex",
        openalex_id=oid,
        works_count=a.get("works_count"),
        cited_by_count=a.get("cited_by_count"),
        h_index=stats.get("h_index"),
        topics=topics,
    )


def find_authors(query: str, limit: int, client: httpx.Client) -> list[Researcher]:
    """By name, ORCID iD or OpenAlex author id (A...)."""
    q = (query or "").strip()
    oid = author_id_of(q)
    if oid:
        data = net.get_json(client, f"{AUTHORS}/{oid}", source="OpenAlex", allow_404=True, params=_params())
        return [_researcher(data)] if data else []
    orcid = orcid_of(q)
    params = (_params(filter=f"orcid:https://orcid.org/{orcid}", **{"per-page": 1}) if orcid
              else _params(search=q, **{"per-page": limit}))
    data = net.get_json(client, AUTHORS, source="OpenAlex", params=params) or {}
    return [_researcher(a) for a in (data.get("results") or [])[:limit]]


def author_works(author_id: str, limit: int, client: httpx.Client) -> list[Paper]:
    """Most recent works first."""
    data = net.get_json(client, API, source="OpenAlex",
                        params=_params(filter=f"author.id:{author_id}", sort="publication_date:desc",
                                       **{"per-page": limit})) or {}
    return [_paper(w) for w in (data.get("results") or [])]


def by_arxiv(aid: str, client: httpx.Client) -> Paper | None:
    """arXiv papers carry DataCite DOIs (10.48550/arXiv.<id>), which OpenAlex indexes."""
    data = net.get_json(client, f"{API}/doi:10.48550/arXiv.{aid}", source="OpenAlex", allow_404=True, params=_params())
    if not data:
        return None
    p = _paper(data)
    p.arxiv_id = p.arxiv_id or aid
    return p
