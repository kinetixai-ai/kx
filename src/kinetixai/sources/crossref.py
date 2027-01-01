"""Crossref works lookup by DOI (metadata only; no abstracts are requested)."""
from __future__ import annotations

import httpx

from .. import net
from ..models import Paper

API = "https://api.crossref.org/works"


def by_doi(doi: str, client: httpx.Client) -> Paper | None:
    data = net.get_json(client, f"{API}/{doi}", source="Crossref", allow_404=True)
    msg = (data or {}).get("message")
    if not msg:
        return None
    authors = [" ".join(x for x in (a.get("given"), a.get("family")) if x) for a in (msg.get("author") or [])]
    year = None
    for key in ("published-print", "published-online", "issued", "created"):
        parts = ((msg.get(key) or {}).get("date-parts") or [[None]])[0]
        if parts and parts[0]:
            year = parts[0]
            break
    return Paper(
        title=((msg.get("title") or [""])[0] or "").strip(),
        authors=[a for a in authors if a],
        year=year,
        venue=((msg.get("container-title") or [None])[0]),
        url=msg.get("URL") or f"https://doi.org/{doi}",
        doi=(msg.get("DOI") or doi),
        citations=msg.get("is-referenced-by-count"),
        source="Crossref",
    )
