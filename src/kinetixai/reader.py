"""The reader: a paper's full text, on this machine.

kx downloads the open PDF from arXiv (or uses a PDF you name), extracts its text locally with pypdf,
and keeps a private copy in your data folder. Nothing about the paper goes to KinetixAI. From the
text it finds the outline, figure and table captions and references, finds words, gives a section,
and answers a question from the paper's own passages, citing pages.

Bounds, so a hostile or broken PDF cannot hang or fill the machine: 60 MiB per PDF, 800 pages,
400,000 characters of text a page, and 180 s of extraction in total.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import config, net
from .rag import bm25
from .rag.text import MissingExtra, chunk, tokens
from .resolve import arxiv_id as parse_arxiv_id, base_id

VERSION = 1
MAX_PDF_BYTES = 60 * 1024 * 1024
MAX_PAGES = 800
MAX_PAGE_CHARS = 400_000
EXTRACT_SECONDS = 180.0
DOWNLOAD_DEADLINE = 180.0
PDF_URL = "https://arxiv.org/pdf/{}"
SOURCE = "arXiv PDF"

# Text from a PDF can carry control characters (terminal escapes among them): dropped at extraction.
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_KNOWN = ("abstract", "introduction", "background", "related work", "preliminaries", "method", "methods",
          "methodology", "approach", "model", "model architecture", "experiments", "experimental setup",
          "evaluation", "results", "analysis", "discussion", "ablation", "ablations", "limitations",
          "conclusion", "conclusions", "future work", "acknowledgements", "acknowledgments", "references",
          "bibliography", "appendix", "supplementary material")
_NUMBERED = re.compile(r"^(?P<num>(?:\d{1,2}|[A-H])(?:\.\d{1,2}){0,3})\.?\s+(?P<title>[A-Z][^\n]{1,80})$")
_CAPTION = re.compile(r"^(?P<kind>Figure|Fig\.|Table)\s*(?P<n>\d{1,3}|[A-Z]\d{1,2})\s*[:.|]\s*(?P<text>\S[^\n]*)", re.I)
_REF_SPLIT = re.compile(r"(?m)^\s*\[(\d{1,4})\]\s+")
_ARXIV_IN = re.compile(r"(?:arXiv[:\s]*|arxiv\.org/(?:abs|pdf)/|CoRR,?\s*abs/)(\d{4}\.\d{4,5})(v\d+)?", re.I)
_DOI_IN = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+[^\s\"<>.,;)\]])")


class ReaderError(Exception):
    """A paper could not be read. The message is safe to show."""


@dataclass
class Doc:
    key: str
    title: str
    source: str                      # "arxiv" or "file"
    arxiv_id: str | None
    pages: list[str]                 # page n is pages[n - 1], line breaks kept
    outline: list[dict] = field(default_factory=list)      # {title, page, level}
    figures: list[dict] = field(default_factory=list)      # {kind, label, caption, page}
    references: list[dict] = field(default_factory=list)   # {n, text, arxiv_id, doi}
    pdf_sha256: str = ""
    read_at: str = ""
    version: int = VERSION

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def summary(self) -> dict:
        words = sum(len(p.split()) for p in self.pages)
        return {"key": self.key, "title": self.title, "source": self.source, "arxiv_id": self.arxiv_id,
                "pages": self.page_count, "words": words, "sections": len(self.outline),
                "figures": sum(1 for f in self.figures if f["kind"] == "figure"),
                "tables": sum(1 for f in self.figures if f["kind"] == "table"),
                "references": len(self.references), "read_at": self.read_at,
                "arxiv_url": f"https://arxiv.org/abs/{self.arxiv_id}" if self.arxiv_id else None}


# ── Where copies live ─────────────────────────────────────────────────────

def cache_dir() -> Path:
    return config.data_dir() / "reader"


def _cache_path(key: str) -> Path:
    return cache_dir() / (re.sub(r"[^A-Za-z0-9._-]", "_", key) + ".json")


def _pdf_path(aid: str) -> Path:
    from .library import pdf_dir
    return pdf_dir() / (re.sub(r"[^A-Za-z0-9._-]", "_", aid) + ".pdf")


def _load_cached(key: str) -> Doc | None:
    try:
        raw = config.read_private_bytes(_cache_path(key), 64 * 1024 * 1024)
    except (OSError, config.UnsafeFile):
        return None
    if not raw:
        return None
    try:
        d = json.loads(raw.decode("utf-8"))
        if d.get("version") != VERSION:
            return None
        return Doc(**{k: d[k] for k in Doc.__dataclass_fields__ if k in d})
    except (ValueError, TypeError, KeyError):
        return None


def _save(doc: Doc) -> None:
    config.write_text_atomic(_cache_path(doc.key), json.dumps(asdict(doc)), private=True)


# ── Opening a paper ───────────────────────────────────────────────────────

def key_of(ref: str) -> tuple[str, str | None, Path | None]:
    """(key, arXiv id, local file) for a reference the user gave: an arXiv id or link, or a path to a
    PDF. Anything else raises ReaderError."""
    ref = (ref or "").strip()
    aid = parse_arxiv_id(ref)
    if aid:
        return f"arxiv:{base_id(aid)}", base_id(aid), None
    p = Path(ref).expanduser()
    try:
        is_pdf = p.suffix.lower() == ".pdf" and p.is_file()
    except OSError:
        is_pdf = False
    if is_pdf:
        real = p.resolve()
        digest = hashlib.sha256(str(real).encode()).hexdigest()[:12]
        return f"file:{real.stem[:40]}-{digest}", None, real
    raise ReaderError(f"give an arXiv id or link (like 1706.03762) or the path to a PDF; {ref[:80]!r} is neither.")


def open_doc(ref: str, *, refresh: bool = False, offline: bool = False, client=None,
             allow_files: bool = True) -> Doc:
    """The paper's full text: from the saved copy, or read now. allow_files=False refuses local paths
    (agents may name only arXiv papers)."""
    key, aid, path = key_of(ref)
    if path is not None and not allow_files:
        raise ReaderError("only arXiv papers can be read here (an id like 1706.03762), not files on this machine.")
    if path is not None:
        data = _read_local(path)
        if not refresh:
            cached = _load_cached(key)
            # A file can change after it was read: reuse the saved text only for the same bytes.
            if cached is not None and cached.pdf_sha256 == hashlib.sha256(data).hexdigest():
                return cached
        title = path.stem
    elif not refresh and (cached := _load_cached(key)) is not None:
        return cached
    if path is None:
        data = _get_arxiv_pdf(aid, offline=offline, refresh=refresh, client=client)
        title = None
    doc = _parse(key, data, source="arxiv" if aid else "file", aid=aid, title=title)
    if aid:
        doc.title = _arxiv_title(aid, client) or doc.title or aid  # arXiv's own title when it answers
    _save(doc)
    return doc


def _read_local(path: Path) -> bytes:
    import stat as stat_mod
    try:
        with open(path, "rb") as fh:
            if not stat_mod.S_ISREG(os.fstat(fh.fileno()).st_mode):
                raise ReaderError("that is not a regular file.")
            data = fh.read(MAX_PDF_BYTES + 1)  # bounded: never more than the cap, whatever stat said
    except OSError as exc:
        raise ReaderError(f"could not read that file ({exc.strerror or exc.__class__.__name__}).")
    if len(data) > MAX_PDF_BYTES:
        raise ReaderError(f"that PDF is larger than {MAX_PDF_BYTES // (1024 * 1024)} MiB.")
    if not data.startswith(b"%PDF"):
        raise ReaderError("that file is not a PDF.")
    return data


def _get_arxiv_pdf(aid: str, *, offline: bool, refresh: bool, client) -> bytes:
    saved = _pdf_path(aid)
    if saved.is_file() and not refresh:
        try:
            data = config.read_private_bytes(saved, MAX_PDF_BYTES, follow=False)
        except (OSError, config.UnsafeFile):
            data = None
        if data and data.startswith(b"%PDF"):
            return data
    if offline:
        raise ReaderError(f"arXiv {aid} has not been read on this machine yet. Run it once online.")
    own = client is None
    c = client or net.client(max_bytes=MAX_PDF_BYTES, deadline=DOWNLOAD_DEADLINE)
    try:
        r = net.request(c, "GET", PDF_URL.format(aid), source=SOURCE, allow_404=True)
    finally:
        if own:
            c.close()
    if r is None:
        raise ReaderError(f"arXiv has no PDF for {aid}.")
    data = r.content
    if not data.startswith(b"%PDF"):
        raise ReaderError(f"arXiv did not return a PDF for {aid}.")
    _write_bytes(saved, data)
    return data


def _write_bytes(path: Path, data: bytes) -> None:
    """Owner-only, through a fresh temp file (a planted link is removed, never written through)."""
    import os
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    config.tighten_dir(path.parent)
    tmp = path.with_suffix(".part")
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _arxiv_title(aid: str, client) -> str | None:
    try:
        from .resolve import resolve
        own = client is None
        c = client or net.client()
        try:
            paper = resolve(aid, c)
        finally:
            if own:
                c.close()
        return _clean(paper.title)[:300] if paper and paper.title else None
    except Exception:  # noqa: BLE001 - the title is a nicety; the text is what matters
        return None


# ── Parsing ───────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    import unicodedata
    text = unicodedata.normalize("NFKC", text or "")  # ligatures (ﬁ, ﬂ) and compatibility forms
    text = _CONTROLS.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return "\n".join(line.strip() for line in text.splitlines())


def _parse(key: str, data: bytes, *, source: str, aid: str | None, title: str | None) -> Doc:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError:
        raise MissingExtra('reading papers needs pypdf: pipx inject kinetixai pypdf  (or pip install "kinetixai[rag]")')
    try:
        reader = PdfReader(io.BytesIO(data))
        n = len(reader.pages)
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
        raise ReaderError(f"the PDF could not be read ({type(exc).__name__}).")
    if n > MAX_PAGES:
        raise ReaderError(f"the PDF has {n} pages; kx reads at most {MAX_PAGES}.")
    started = time.monotonic()
    pages: list[str] = []
    for i, page in enumerate(reader.pages):
        if time.monotonic() - started > EXTRACT_SECONDS:
            raise ReaderError(f"reading the PDF took longer than {int(EXTRACT_SECONDS)} s; stopped at page {i + 1}.")
        try:
            txt = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - one bad page must not stop the rest
            txt = ""
        pages.append(_clean(txt)[:MAX_PAGE_CHARS])
    if not any(p.strip() for p in pages):
        raise ReaderError("the PDF has no text layer (it may be scanned images); kx cannot read it.")
    doc = Doc(key=key, title=_title(reader, pages, title), source=source, arxiv_id=aid, pages=pages,
              pdf_sha256=hashlib.sha256(data).hexdigest(),
              read_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    doc.outline = _outline(reader, pages)
    doc.figures = _figures(pages)
    doc.references = _references(pages, doc.outline)
    return doc


def _title(reader, pages: list[str], given: str | None) -> str:
    try:
        meta = (reader.metadata.title or "").strip() if reader.metadata else ""
    except Exception:  # noqa: BLE001
        meta = ""
    if meta and len(meta) > 8 and not meta.lower().startswith(("microsoft word", "untitled")):
        return _clean(meta)[:300]
    if given:
        return given
    for line in (pages[0] if pages else "").splitlines():
        if len(line) > 8 and not re.search(r"arxiv|preprint|@|\d{4}\.\d{4}", line, re.I):
            return line[:300]
    return ""


def _outline(reader, pages: list[str]) -> list[dict]:
    out: list[dict] = []
    try:
        def walk(items, level):
            for it in items:
                if isinstance(it, list):
                    walk(it, level + 1)
                    continue
                try:
                    title = _clean(str(it.title))[:120]
                    page = reader.get_destination_page_number(it) + 1
                except Exception:  # noqa: BLE001
                    continue
                if title:
                    out.append({"title": title, "page": page, "level": level})
        walk(reader.outline or [], 1)
    except Exception:  # noqa: BLE001 - many PDFs have no usable outline
        out = []
    if len(out) >= 3:
        return _numbered(out[:300])
    # No outline in the PDF: section headings from the text (numbered, or the usual names).
    seen: set[str] = set()
    found: list[dict] = []
    for pno, text in enumerate(pages, 1):
        for line in text.splitlines():
            line = line.strip()
            if not 3 <= len(line) <= 90:
                continue
            m = _NUMBERED.match(line)
            low = line.lower().rstrip(".:")
            if m and not re.search(r"\d{2,}|[=<>%]|\s{2}", m.group("title")) and len(m.group("title").split()) <= 9:
                level = m.group("num").count(".") + 1
                title = f"{m.group('num')} {m.group('title').strip()}"
            elif low in _KNOWN or re.sub(r"^[ivx]+\.?\s+", "", low) in _KNOWN:
                level, title = 1, line.rstrip(".:")
            else:
                continue
            k = title.lower()
            if k not in seen:
                seen.add(k)
                found.append({"title": title[:120], "page": pno, "level": level})
    return _numbered(found[:300])


def _numbered(items: list[dict]) -> list[dict]:
    """Adds "num" (3, 3.2, 3.2.1) from each entry's own number, or from its place among the levels."""
    count = [0] * 8
    for o in items:
        m = re.match(r"^((?:\d{1,2}|[A-H])(?:\.\d{1,2}){0,3})\s", o["title"])
        lvl = max(1, min(int(o.get("level") or 1), 8))
        count[lvl - 1] += 1
        for j in range(lvl, 8):
            count[j] = 0
        if o["title"].lower().rstrip(".:") in ("abstract", "references", "bibliography", "acknowledgements", "acknowledgments"):
            o["num"] = None
            count[lvl - 1] -= 1 if lvl == 1 else 0
            continue
        o["num"] = m.group(1) if m else ".".join(str(c) for c in count[:lvl])
    return items


def _figures(pages: list[str]) -> list[dict]:
    out, seen = [], set()
    for pno, text in enumerate(pages, 1):
        for line in text.splitlines():
            m = _CAPTION.match(line.strip())
            if not m:
                continue
            kind = "table" if m.group("kind").lower().startswith("tab") else "figure"
            label = f"{'Table' if kind == 'table' else 'Figure'} {m.group('n')}"
            if label in seen:
                continue
            seen.add(label)
            out.append({"kind": kind, "label": label, "caption": m.group("text").strip()[:300], "page": pno})
    return out[:400]


def _references(pages: list[str], outline: list[dict]) -> list[dict]:
    start = None
    for o in reversed(outline):
        if o["title"].lower().rstrip(".:").split(" ", 1)[-1] in ("references", "bibliography") or \
                o["title"].lower().rstrip(".:") in ("references", "bibliography"):
            start = o["page"]
            break
    if start is None:
        for pno in range(len(pages), 0, -1):
            if re.search(r"(?m)^\s*(references|bibliography)\s*$", pages[pno - 1], re.I):
                start = pno
                break
    if start is None:
        return []
    text = "\n".join(pages[start - 1:])
    m = re.search(r"(?mi)^\s*(references|bibliography)\s*$", text)
    if m:
        text = text[m.end():]
    parts = _REF_SPLIT.split(text)
    refs: list[dict] = []
    if len(parts) > 3:
        it = iter(parts[1:])
        for n, body in zip(it, it):
            refs.append(_ref(int(n), body))
    else:  # author-year style: one reference per paragraph-ish block
        blocks = re.split(r"\n(?=[A-Z][A-Za-z\-']+,?\s+(?:[A-Z]\.|[A-Z][a-z]+))", text)
        for i, body in enumerate(blocks, 1):
            if len(body.strip()) > 20:
                refs.append(_ref(i, body))
    return refs[:1000]


def _ref(n: int, body: str) -> dict:
    flat = " ".join(body.split())[:600]
    a = _ARXIV_IN.search(flat)
    d = _DOI_IN.search(flat)
    return {"n": n, "text": flat, "arxiv_id": a.group(1) if a else None, "doi": d.group(1) if d else None}


# ── Using a paper ─────────────────────────────────────────────────────────

def find(doc: Doc, query: str, limit: int = 20) -> list[dict]:
    """Each place the words appear: page and a short context."""
    q = (query or "").strip()
    if not q:
        raise ReaderError("give words to find.")
    pat = re.compile(re.escape(q), re.I)
    hits = []
    for pno, text in enumerate(doc.pages, 1):
        flat = " ".join(text.split())
        last_end = -10_000
        for m in pat.finditer(flat):
            if m.start() - last_end < 120:  # the same spot (a heading and the sentence under it)
                continue
            last_end = m.end()
            a, b = max(0, m.start() - 90), min(len(flat), m.end() + 90)
            hits.append({"page": pno, "context": ("…" if a else "") + flat[a:b] + ("…" if b < len(flat) else "")})
            if len(hits) >= limit:
                return hits
    return hits


def page_text(doc: Doc, first: int, last: int | None = None) -> list[dict]:
    last = last or first
    if not 1 <= first <= doc.page_count or last < first:
        raise ReaderError(f"pages run from 1 to {doc.page_count}.")
    last = min(last, doc.page_count, first + 9)  # at most 10 pages at a time
    return [{"page": p, "text": doc.pages[p - 1]} for p in range(first, last + 1)]


def section(doc: Doc, name: str) -> dict:
    """A section by (part of) its outline title: its text from its heading to the next heading of the
    same or a higher level."""
    want = (name or "").strip().lower()
    if not want:
        raise ReaderError("give a section name, like Method or 3.2.")
    idx = next((i for i, o in enumerate(doc.outline) if (o.get("num") or "") == want.rstrip(".")), None)
    if idx is None:
        idx = next((i for i, o in enumerate(doc.outline) if o["title"].lower() == want), None)
    if idx is None:
        idx = next((i for i, o in enumerate(doc.outline) if want in o["title"].lower()), None)
    if idx is None:
        names = ", ".join(o["title"] for o in doc.outline[:12])
        raise ReaderError(f"no section called {name!r}." + (f" Sections: {names}." if names else " This PDF has no outline."))
    head = doc.outline[idx]
    nxt = next((o for o in doc.outline[idx + 1:] if o["level"] <= head["level"]), None)
    start, end = head["page"], (nxt["page"] if nxt else doc.page_count)
    text = "\n".join(doc.pages[start - 1:end])
    # Trim to the heading line itself, and to the next heading's line, when they are found as lines
    # of their own (a phrase in running text does not count).
    def heading_at(o: dict, after: int = 0) -> int:
        t = o["title"]
        words = t.split(" ", 1)[-1] if re.match(r"^[\dA-H.]+\s", t) else t
        # The numbered heading first (3.2.2 Multi-Head Attention): a figure label can repeat the words.
        num = o.get("num")
        if num:
            m = re.compile(r"(?mi)^\s*" + re.escape(num) + r"\.?\s+" + re.escape(words) + r"\s*$").search(text, after)
            if m:
                return m.start()
        m = re.compile(r"(?mi)^\s*(?:[\dA-H]+(?:\.\d+)*\.?\s+)?" + re.escape(words) + r"\s*$").search(text, after)
        return m.start() if m else -1
    i = heading_at(head)
    if i >= 0:
        text = text[i:]
    if nxt:
        j = heading_at(nxt, 1)
        if j > 0:
            text = text[:j]
    r = re.search(r"(?mi)^\s*(references|bibliography)\s*$", text)
    if r and r.start() > 0 and head["title"].lower() not in ("references", "bibliography"):
        text = text[:r.start()]  # a last section ends where the reference list starts
    return {"title": head["title"], "pages": [start, end], "text": text.strip()}


def _passages(doc: Doc) -> list[dict]:
    out = []
    for pno, text in enumerate(doc.pages, 1):
        for piece in chunk(" ".join(text.split()), size=120, overlap=30):
            out.append({"page": pno, "text": piece})
    return out


def ask(doc: Doc, question: str, *, k: int = 5, llm: bool = False, model: str | None = None,
        notes: list[dict] | None = None, confined: bool = False) -> dict:
    """The paper's own passages that best answer the question (BM25 over the full text), each with its
    page; with llm=True and a usable Ollama, also a written answer citing them."""
    q = (question or "").strip()
    if not q:
        raise ReaderError("give a question.")
    k = max(1, min(int(k or 5), 12))
    passages = _passages(doc)
    extra = [{"page": n.get("page"), "text": f"{n.get('quote') or ''} {n.get('text') or ''}".strip(), "note_id": n["id"]}
             for n in (notes or [])]
    allp = passages + extra
    if not allp:
        return {"question": q, "passages": [], "answer": None}
    engine = bm25.BM25([tokens(p["text"]) for p in allp])
    scores = engine.scores(tokens(q))
    ranked = sorted(range(len(allp)), key=lambda i: scores[i], reverse=True)[:k]
    picked = [dict(allp[i], n=j + 1, score=round(scores[i], 3)) for j, i in enumerate(ranked) if scores[i] > 0]
    result = {"question": q, "paper": doc.key, "title": doc.title, "passages": picked, "answer": None,
              "retrieval": "bm25 over the full text" + (" and your notes" if extra else "")}
    if llm and picked:
        result.update(_llm_answer(doc, q, picked, model=model, confined=confined))
    return result


def _llm_answer(doc: Doc, q: str, picked: list[dict], *, model: str | None, confined: bool) -> dict:
    from .rag import index as rag_index, ollama
    cfg = config.load()
    url = cfg["ollama_url"]
    if not rag_index.ollama_allowed(cfg, confined=confined):
        return {"note": "Ollama is not on this machine and allow_remote_ollama is off; passages only."}
    model = model or cfg.get("ollama_model")
    ctx = "\n\n".join(rag_index._fence({"n": p["n"], "title": doc.title, "page": p.get("page"), "text": p["text"]}) for p in picked)
    messages = [{"role": "system", "content": rag_index.SYSTEM},
                {"role": "user", "content": f"Passages from one paper:\n\n{ctx}\n\nQuestion: {q}"}]
    try:
        import httpx
        with ollama.client(url, httpx.Timeout(rag_index.ANSWER_TIMEOUT), deadline=rag_index.ANSWER_DEADLINE) as cl:
            answer = ollama.chat(url, model, messages, cl) or None
    except Exception as exc:  # noqa: BLE001 - passages still answer the question
        return {"note": f"Ollama did not answer ({type(exc).__name__}); passages only."}
    cites = rag_index.check_citations(answer, picked)
    out = {"answer": answer, "model": model, "citations_checked": cites}
    if answer and cites["unknown"]:
        out["note"] = f"The answer cites passages {cites['unknown']} that were not given: check it against the passages."
    return out


def forget(ref: str) -> bool:
    """Delete the saved text of one paper (its PDF stays in the library folder)."""
    key, _, _ = key_of(ref)
    try:
        _cache_path(key).unlink()
        return True
    except FileNotFoundError:
        return False
