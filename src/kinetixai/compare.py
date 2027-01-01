"""Compare 2 to 10 arXiv papers.

The comparison itself comes from KinetixAI's public compare service (/api/research/compare): fixed
rules over each paper's arXiv abstract and metadata find the datasets, metrics and reported results,
each with the sentence it came from, and which results can be set side by side. No account is
needed and nothing about you is sent.

With full=True kx also reads each paper's full text on this machine (kx read) and adds, for every
dataset and metric found, the pages of each paper that mention it, plus each paper's outline,
table and figure counts, code links and whether it has limitations or ablation sections. That part
never leaves the machine.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

from . import config, feeds, net
from .resolve import arxiv_id as parse_arxiv_id, base_id

MIN, MAX = 2, 10
PATH = "/api/research/compare"
MAX_REPLY = 8 * 1024 * 1024  # same as the cache cap, so a saved reply can always be read back
_CODE = re.compile(r"https?://(?:github\.com|gitlab\.com|huggingface\.co)/[\w.\-]+/[\w.\-]+", re.I)


class CompareError(Exception):
    """A comparison could not be made. The message is safe to show."""

    def __init__(self, message: str = "", *, not_found: bool = False):
        super().__init__(message)
        self.not_found = not_found


def ids(refs: list[str]) -> list[str]:
    out, bad = [], []
    for r in refs:
        for part in re.split(r"[,\s]+", r or ""):
            if not part:
                continue
            aid = parse_arxiv_id(part)
            (out.append(base_id(aid)) if aid else bad.append(part))
    if bad:
        raise CompareError(f"not arXiv ids: {', '.join(b[:40] for b in bad[:5])}. Use ids like 1706.03762.")
    uniq = list(dict.fromkeys(out))
    if len(uniq) < MIN:
        raise CompareError(f"give at least {MIN} different arXiv papers.")
    if len(uniq) > MAX:
        raise CompareError(f"compare at most {MAX} papers at a time.")
    return uniq


def _cache_path(ep: str, key: str):
    h = hashlib.sha256(f"{ep}|{key}".encode()).hexdigest()[:20]
    return config.data_dir() / "cache" / f"compare-{h}.json"


def compare(refs: list[str], *, endpoint: str | None = None, full: bool = False, offline: bool = False,
            refresh: bool = False, client=None) -> dict:
    papers = ids(refs)
    if endpoint is None:
        # Same rule as the feeds: a refused endpoint or settings file is never replaced by the public site.
        refused = config.endpoint_refusal()
        if not refused and config.refusal() and not os.environ.get("KINETIXAI_ENDPOINT"):
            refused = config.refusal()
        if refused:
            raise CompareError(f"{refused}, so kx will not guess which KinetixAI endpoint to compare with. "
                               "Fix it with `kx config set endpoint`.")
    ep = (endpoint or config.get("endpoint")).rstrip("/")
    key = ",".join(papers)
    path = _cache_path(ep, key)
    data = None
    if not refresh:
        try:
            raw = config.read_private_bytes(path, 8 * 1024 * 1024)
            data = json.loads(raw.decode("utf-8")) if raw else None
        except (OSError, ValueError, config.UnsafeFile):
            data = None
    if refresh and offline:
        raise CompareError("--refresh and --offline cannot be used together.")
    if data is not None and not isinstance(data, dict):
        data = None
    if data is None or refresh:
        if offline:
            raise CompareError("this comparison has not been made on this machine yet. Run it once online.")
        feeds._require_https(ep)
        own = client is None
        c = client or feeds._feed_client(ep, max_bytes=MAX_REPLY)
        try:
            r = net.request(c, "GET", ep + PATH, source="KinetixAI compare", allow_404=True,
                            params={"papers": key}, retries=1)
        finally:
            if own:
                c.close()
        if r is None:
            raise CompareError(f"{ep} has no compare service; it needs the current kinetixai.ai.", not_found=True)
        try:
            data = r.json()
        except ValueError:
            raise CompareError("the compare service did not answer with JSON.")
        if not isinstance(data, dict):
            raise CompareError("the compare service sent an answer kx does not understand.")
        if not data.get("ok", True) is True or "papers" not in data:
            raise CompareError(str(data.get("error") or "the compare service refused the request.")[:300])
        config.write_text_atomic(path, json.dumps(data, ensure_ascii=False), private=True)
        data["cached"] = False
    else:
        data["cached"] = True
    data.pop("full_text", None)  # only kx writes this part, and only with --full
    if not isinstance(data.get("summary"), dict):
        data["summary"] = {}
    if full:
        data["full_text"] = _full(data, papers, offline=offline)
    return data


def _full(data: dict, asked: list[str], *, offline: bool) -> dict:
    """Per paper: pages that mention each compared dataset and metric, and what the full text holds."""
    from . import reader
    terms = [d.get("name") for d in data.get("datasets") or [] if d.get("name")] + \
            [m.get("name") for m in data.get("metrics") or [] if m.get("name")]
    out: dict = {"note": "Read on this machine from each paper's arXiv PDF by simple rules: pages where a "
                         "name appears, not a judgement of what the paper reports. Check the page.",
                 "papers": {}}
    for p in data.get("papers") or []:
        ref = p.get("ref")
        aid = parse_arxiv_id(str(p.get("arxiv_id") or ""))
        aid = base_id(aid) if aid else None
        if not aid or aid not in asked:
            continue  # the reply names which papers, never which file: only the ids the user asked for are read
        try:
            doc = reader.open_doc(aid, offline=offline, allow_files=False)
        except (reader.ReaderError, net.SourceError, Exception) as exc:  # noqa: BLE001 - one paper must not stop the rest
            out["papers"][ref] = {"arxiv_id": aid, "error": str(exc)[:200]}
            continue
        flat = [" ".join(t.split()).lower() for t in doc.pages]
        mentions = {}
        for t in terms:
            pat = re.compile(r"(?<!\w)" + re.escape(t.lower()) + r"(?!\w)")
            pages = [i + 1 for i, txt in enumerate(flat) if pat.search(txt)]
            if pages:
                mentions[t] = pages
        titles = " | ".join(o["title"].lower() for o in doc.outline)
        code = sorted(set(m.group(0).rstrip(".,)") for txt in doc.pages for m in _CODE.finditer(txt)))[:10]
        out["papers"][ref] = {
            "arxiv_id": aid, "pages": doc.page_count, "sections": len(doc.outline),
            "tables": sum(1 for f in doc.figures if f["kind"] == "table"),
            "figures": sum(1 for f in doc.figures if f["kind"] == "figure"),
            "references": len(doc.references), "code_links": code,
            "has_limitations": "limitation" in titles, "has_ablation": "ablation" in titles or "variation" in titles,
            "mentions": mentions,
        }
    return out
