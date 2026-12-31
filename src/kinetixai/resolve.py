"""Turn whatever the user typed (arXiv id or URL, DOI, HF paper link) into a Paper."""
from __future__ import annotations

import re

import httpx

from . import net
from .models import Paper
from .sources import arxiv, crossref, openalex

_NEW = r"\d{4}\.\d{4,5}(?:v\d+)?"
_OLD = r"[a-z][a-z\-]*(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?"
ARXIV_RE = re.compile(rf"^(?:{_NEW}|{_OLD})$")
_IN_URL = re.compile(rf"(?:arxiv\.org/(?:abs|pdf|html)/|huggingface\.co/papers/|hf\.co/papers/)({_NEW}|{_OLD})")
# A DOI is a path at fixed hosts (OpenAlex, Crossref): no query, fragment or `..` segment can ride along.
DOI_RE = re.compile(r"^10\.\d{4,9}/[^\s?#\\]+$")


def arxiv_id(text: str) -> str | None:
    """'arXiv:2205.14135', '2205.14135v2', an arxiv.org or HF paper URL -> '2205.14135v2'."""
    t = (text or "").strip()
    m = _IN_URL.search(t)
    if m:
        return m.group(1).removesuffix(".pdf")
    if t.lower().startswith("arxiv:"):
        t = t[6:].strip()
    return t if ARXIV_RE.match(t) else None


def base_id(aid: str) -> str:
    return re.sub(r"v\d+$", "", aid)


def doi(text: str) -> str | None:
    t = (text or "").strip()
    for pre in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if t.lower().startswith(pre):
            t = t[len(pre):]
    if (not DOI_RE.match(t) or any(seg in (".", "..") for seg in t.split("/"))
            or re.search(r"%(?:2e|2f|3f|23|5c|25)", t, re.IGNORECASE)):
        return None
    return t


def resolve(ident: str, client: httpx.Client) -> Paper | None:
    """Fetch one paper's metadata. arXiv ids go to arXiv, then OpenAlex (via the
    arXiv DOI); DOIs go to OpenAlex, then Crossref."""
    aid = arxiv_id(ident)
    if aid:
        try:
            r = net.request(client, "GET", arxiv.API, source="arXiv", params={"id_list": aid, "max_results": 1})
            papers = arxiv._parse(r.text) if r is not None else []
            papers = [p for p in papers if p.title and p.title.lower() != "error"]
            if papers:
                return papers[0]
        except (net.SourceError, ValueError):
            pass
        return openalex.by_arxiv(base_id(aid), client)

    d = doi(ident)
    if d:
        try:
            data = net.get_json(client, f"https://api.openalex.org/works/doi:{d}", source="OpenAlex", allow_404=True)
            if data:
                return openalex._paper(data)
        except net.SourceError:
            pass
        return crossref.by_doi(d, client)
    return None
