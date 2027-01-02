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
MAX_TOTAL_CHARS = 20_000_000
WORKER_FLAG = "--kx-pdf-worker"
MAX_CACHE_BYTES = 64 * 1024 * 1024  # the size _load_cached reads back
AGENT_NEW_PAPERS = 25  # new arXiv downloads one MCP server process may make for an agent
MAX_WORKER_MEMORY = 3 * 1024 * 1024 * 1024  # address space for the PDF reader process (Linux)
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

    def __init__(self, message: str = "", *, not_found: bool = False):
        super().__init__(message)
        self.not_found = not_found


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
    by_agent: bool = False           # read only through an MCP tool: not added to the RAG index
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
    text = json.dumps(asdict(doc), ensure_ascii=False)
    if len(text.encode("utf-8")) > MAX_CACHE_BYTES:
        return  # too large to read back: used for this call, read again next time
    config.write_text_atomic(_cache_path(doc.key), text, private=True)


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
        stem = re.sub(r"[^\w.\-]+", "_", real.stem)[:40].strip("_.") or "pdf"
        return f"file:{stem}-{digest}", None, real
    raise ReaderError(f"give an arXiv id or link (like 1706.03762) or the path to a PDF; {ref[:80]!r} is neither.")


def open_doc(ref: str, *, refresh: bool = False, offline: bool = False, client=None,
             allow_files: bool = True, agent: bool = False) -> Doc:
    """The paper's full text: from the saved copy, or read now. allow_files=False refuses local paths
    (agents may name only arXiv papers). agent=True: an MCP call, counted against AGENT_NEW_PAPERS and
    kept out of the RAG index until the user reads the paper themselves."""
    if refresh and offline:
        raise ReaderError("--refresh and --offline cannot be used together.")
    key, aid, path = key_of(ref)
    if path is not None and not allow_files:
        raise ReaderError("only arXiv papers can be read here (an id like 1706.03762), not files on this machine.")
    doc = _open(key, aid, path, refresh=refresh, offline=offline, client=client, agent=agent)
    if doc.by_agent and not agent:
        doc.by_agent = False  # the user read it: from now on it is theirs, and indexed
        _save(doc)
    return doc


_agent_new: list[str] = []  # papers this process downloaded for an agent
import threading as _threading  # noqa: E402
_agent_lock = _threading.Lock()


def _open(key, aid, path, *, refresh, offline, client, agent) -> Doc:
    if path is not None:
        data = _read_local(path)
        if not refresh:
            cached = _load_cached(key)
            # A file can change after it was read: reuse the saved text only for the same bytes.
            if cached is not None and cached.pdf_sha256 == hashlib.sha256(data).hexdigest():
                return cached
        title = path.stem
    elif (not refresh and (cached := _load_cached(key)) is not None and cached.key == key
          and cached.arxiv_id == aid and _matches_saved_pdf(cached)):
        return cached
    if path is None:
        new = agent and not _pdf_path(aid).is_file()
        if new:
            with _agent_lock:  # tool calls can run in parallel threads: reserve the slot first
                if len(_agent_new) >= AGENT_NEW_PAPERS:
                    raise ReaderError(f"this session already downloaded {AGENT_NEW_PAPERS} new papers for the agent; "
                                      "read more with kx read, or restart the MCP server.")
                _agent_new.append(aid)
        try:
            data = _get_arxiv_pdf(aid, offline=offline, refresh=refresh, client=client)
        except BaseException:
            if new:
                with _agent_lock:
                    _agent_new.remove(aid)  # a failed download does not use the quota
            raise
        title = None
    doc = _parse(key, data, source="arxiv" if aid else "file", aid=aid, title=title)
    doc.by_agent = agent
    if aid:
        # arXiv's own title when it answers; offline, the PDF's.
        doc.title = (None if offline else _arxiv_title(aid, client)) or doc.title or aid
    _save(doc)
    return doc


def _matches_saved_pdf(doc: Doc) -> bool:
    """Saved arXiv text is used only while the PDF it was read from is still the saved one, so a
    text file dropped into the reader folder cannot pass as a paper."""
    if doc.source != "arxiv" or not doc.arxiv_id:
        return False
    try:
        data = config.read_private_bytes(_pdf_path(doc.arxiv_id), MAX_PDF_BYTES, follow=False)
    except (OSError, config.UnsafeFile):
        return False
    return bool(data) and hashlib.sha256(data).hexdigest() == doc.pdf_sha256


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
    c = client or _arxiv_client()
    try:
        r = net.request(c, "GET", PDF_URL.format(aid), source=SOURCE, allow_404=True)
    finally:
        if own:
            c.close()
    if r is None:
        raise ReaderError(f"arXiv has no PDF for {aid}.", not_found=True)
    data = r.content
    if not data.startswith(b"%PDF"):
        raise ReaderError(f"arXiv did not return a PDF for {aid}.")
    _write_bytes(saved, data)
    return data


def _arxiv_client():
    """Downloads stay on https arXiv hosts, redirects included."""
    c = net.client(max_bytes=MAX_PDF_BYTES, deadline=DOWNLOAD_DEADLINE)

    def arxiv_only(request) -> None:
        host = (request.url.host or "").lower()
        if request.url.scheme != "https" or not (host == "arxiv.org" or host.endswith(".arxiv.org")):
            raise net.SourceError(SOURCE, f"arXiv tried to send kx to another address ({request.url.scheme}://"
                                          f"{host}); kx does not follow it.")
    c.event_hooks = {"request": [arxiv_only], "response": list(c.event_hooks.get("response", []))}
    return c


def _write_bytes(path: Path, data: bytes) -> None:
    """Owner-only, through a fresh temp file (a planted link is removed, never written through)."""
    import os
    config.make_private_dirs(path.parent)
    config.tighten_dir(path.parent)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{os.urandom(4).hex()}.part")  # per call: parallel downloads
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()  # no half-written file left behind (disk full, interrupted)
        except OSError:
            pass
        raise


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
    raw = _extract(data)
    pages = raw["pages"]
    if not any(p.strip() for p in pages):
        raise ReaderError("the PDF has no text layer (it may be scanned images); kx cannot read it.")
    doc = Doc(key=key, title=_title(raw.get("meta_title") or "", pages, title), source=source, arxiv_id=aid,
              pages=pages, pdf_sha256=hashlib.sha256(data).hexdigest(),
              read_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    doc.outline = _outline(raw.get("outline") or [], pages)
    doc.figures = _figures(pages)
    doc.references = _references(pages, doc.outline)
    return doc


def _extract(data: bytes) -> dict:
    """pypdf's work, in a child process where possible: a hostile PDF that loops or eats memory is
    stopped by a wall-clock limit (a CPU limit on Linux and macOS, a memory limit on Linux) and cannot hang kx or
    the MCP server. The standalone binary starts itself as the reader (WORKER_FLAG). The reader runs in
    its own process group, and the whole group is killed at the limit, so a one-file binary's inner
    process cannot stay behind."""
    try:
        import pypdf  # noqa: F401
    except ImportError:
        raise MissingExtra('reading papers needs pypdf: pipx inject kinetixai pypdf  (or pip install "kinetixai[rag]")')
    import sys
    if os.environ.get("KX_PDF_IN_PROCESS") == "1":  # tests only: no separate process
        return extract_pages(data)
    import subprocess
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, WORKER_FLAG]  # the standalone binary runs itself as the reader
    else:
        root = str(Path(__file__).resolve().parent.parent)
        code = f"import sys; sys.path[0] = {root!r}; from kinetixai.reader import _worker_main; _worker_main()"
        cmd = [sys.executable, "-E", "-c", code]
    try:
        r = _run_worker(cmd, data)
    except subprocess.TimeoutExpired:
        raise ReaderError(f"reading the PDF took longer than {int(EXTRACT_SECONDS)} s; kx stopped it.")
    except OSError as exc:
        raise ReaderError(f"could not start the PDF reader ({type(exc).__name__}).")
    try:
        out = json.loads(r.stdout.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        out = None
    if r.returncode != 0 or not isinstance(out, dict):
        raise ReaderError("the PDF could not be read (the reader stopped: it may be damaged, or too large to read "
                          "safely).")
    if out.get("error"):
        raise ReaderError(str(out["error"])[:300])
    if not isinstance(out.get("pages"), list) or not all(isinstance(p, str) for p in out["pages"]):
        raise ReaderError("the PDF could not be read.")
    return out


def _run_worker(cmd: list[str], data: bytes):
    """The reader process, in its own process group, killed as a whole at the time limit."""
    import signal
    import subprocess
    posix = os.name == "posix"
    kw = {"start_new_session": True} if posix else {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **kw)
    try:
        out, _ = proc.communicate(data, timeout=EXTRACT_SECONDS + 5)
    except subprocess.TimeoutExpired:
        if posix:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        else:  # pragma: no cover - Windows
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],  # noqa: S603,S607 - fixed command
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        proc.kill()
        proc.communicate()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, b"")


def _worker_main() -> None:  # pragma: no cover - runs in the child process
    import sys
    try:
        import resource
        cpu = int(EXTRACT_SECONDS) + 10
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))  # stops a loop even if the parent is gone
    except (ImportError, ValueError, OSError, AttributeError):
        pass
    try:
        import resource
        limit = MAX_WORKER_MEMORY
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, ValueError, OSError, AttributeError):
        pass  # not on this platform (Windows; macOS ignores RLIMIT_AS): the wall-clock limit still holds
    data = sys.stdin.buffer.read(MAX_PDF_BYTES + 1)
    try:
        out = extract_pages(data)
    except ReaderError as exc:
        out = {"error": str(exc)}
    except MemoryError:
        out = {"error": "the PDF needs too much memory to read safely."}
    sys.stdout.write(json.dumps(out, ensure_ascii=False))


def extract_pages(data: bytes) -> dict:
    """{pages, meta_title, outline} from PDF bytes, with the page, per-page, total and time caps."""
    if len(data) > MAX_PDF_BYTES:
        raise ReaderError(f"that PDF is larger than {MAX_PDF_BYTES // (1024 * 1024)} MiB.")
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError
    try:
        reader = PdfReader(io.BytesIO(data))
        n = len(reader.pages)
    except (PdfReadError, ValueError, KeyError, TypeError, OSError, RecursionError) as exc:
        raise ReaderError(f"the PDF could not be read ({type(exc).__name__}).")
    if n > MAX_PAGES:
        raise ReaderError(f"the PDF has {n} pages; kx reads at most {MAX_PAGES}.")
    started = time.monotonic()
    pages: list[str] = []
    total = 0
    for i, page in enumerate(reader.pages):
        if time.monotonic() - started > EXTRACT_SECONDS:
            raise ReaderError(f"reading the PDF took longer than {int(EXTRACT_SECONDS)} s; stopped at page {i + 1}.")
        try:
            txt = page.extract_text() or ""
        except MemoryError:
            raise
        except Exception:  # noqa: BLE001 - one bad page must not stop the rest
            txt = ""
        txt = _clean(txt)[:MAX_PAGE_CHARS]
        total += len(txt)
        if total > MAX_TOTAL_CHARS:
            raise ReaderError(f"the PDF has more than {MAX_TOTAL_CHARS // 1_000_000} million characters of text.")
        pages.append(txt)
    try:
        meta = (reader.metadata.title or "").strip() if reader.metadata else ""
    except Exception:  # noqa: BLE001
        meta = ""
    return {"pages": pages, "meta_title": _clean(str(meta))[:300], "outline": _pdf_outline(reader)}


def _pdf_outline(reader) -> list[dict]:
    out: list[dict] = []
    try:
        def walk(items, level):
            for it in items:
                if len(out) >= 300:
                    return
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
        return []
    return out


def _title(meta: str, pages: list[str], given: str | None) -> str:
    if meta and len(meta) > 8 and not meta.lower().startswith(("microsoft word", "untitled")):
        return _clean(meta)[:300]
    if given:
        return given
    for line in (pages[0] if pages else "").splitlines():
        if len(line) > 8 and not re.search(r"arxiv|preprint|@|\d{4}\.\d{4}", line, re.I):
            return line[:300]
    return ""


def _outline(pdf_outline: list[dict], pages: list[str]) -> list[dict]:
    out = [o for o in pdf_outline if isinstance(o, dict) and o.get("title") and isinstance(o.get("page"), int)]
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
            if m and m.group("num")[0].isalpha() and pno == 1:
                m = None  # a title-page line such as "A Tiny Study ..." is not appendix A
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
        m = re.match(r"^((?:\d{1,2}|[A-H])(?:\.\d{1,2}){0,3})\.?\s+(?=\S)", o["title"])
        if m and m.group(1)[0].isalpha() and (o.get("page") or 1) <= 1:
            m = None  # "A Tiny Study ..." on the title page is a title, not appendix A
        if m:
            o["title"] = o["title"][m.end():]  # the number is shown from "num", not twice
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
    starts, pos = [], 0  # where each page begins in text, to report the pages the section really covers
    for pg in doc.pages[start - 1:end]:
        starts.append(pos)
        pos += len(pg) + 1
    lo, hi = 0, len(text)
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
        lo = i
    if nxt:
        j = heading_at(nxt, lo + 1)
        if j > lo:
            hi = j
    r = re.compile(r"(?mi)^\s*(references|bibliography)\s*$").search(text, lo, hi)
    if r and r.start() > lo and head["title"].lower() not in ("references", "bibliography"):
        hi = r.start()  # a last section ends where the reference list starts
    body = text[lo:hi].strip()
    first = start + max(k for k, off in enumerate(starts) if off <= lo)
    last = start + max(k for k, off in enumerate(starts) if off < max(hi, lo + 1))
    return {"title": head["title"], "pages": [first, max(first, last)], "text": body}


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
    extra = [{"page": n.get("page"), "text": f"{n.get('quote') or ''} {n.get('text') or ''}".strip(), "note_id": n["id"],
              "by_agent": n.get("source") == "agent"}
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
    if model and model.strip().lower() in ("default", "auto"):
        model = None
    model = model or cfg.get("ollama_model")
    installed = ollama.models(url)
    if installed is None:
        return {"note": "Ollama is not running on this machine, so here are the passages. Start it for written answers."}
    use = ollama.resolve_model(installed, model)
    if use is not None and ollama.is_cloud_model(use) and not cfg.get("allow_remote_ollama"):
        return {"note": f"{use} runs on Ollama's cloud, so the paper's text and your notes would leave this machine. "
                        "Pick a local model with --model, or run `kx config set allow_remote_ollama true`. Passages only."}
    if use is None:
        return {"note": f"Model {model} is not pulled. Run: ollama pull {model}, or pick one from `ollama list` "
                        "with --model. Passages only."}
    def source(p):
        # The user's notes are marked as notes, so the answer never presents a note as the paper's finding.
        if p.get("note_id"):
            return f"a note an AI agent added on {doc.key}" if p.get("by_agent") else f"the user's own note on {doc.key}"
        return doc.title
    ctx = "\n\n".join(rag_index._fence({"n": p["n"], "title": source(p), "page": p.get("page"), "text": p["text"]})
                       for p in picked)
    has_notes = any(p.get("note_id") for p in picked)
    head = ("Passages from one paper, and notes on it (their source says whose: the user's own, or added by an "
            "AI agent; a note is not the paper's finding, so say \"your note\" or \"a note an AI agent added\" "
            "when you use one)" if has_notes else "Passages from one paper")
    messages = [{"role": "system", "content": rag_index.SYSTEM},
                {"role": "user", "content": f"{head}:\n\n{ctx}\n\nQuestion: {q}"}]
    try:
        import httpx
        with ollama.client(url, httpx.Timeout(rag_index.ANSWER_TIMEOUT), deadline=rag_index.ANSWER_DEADLINE) as cl:
            answer = ollama.chat(url, use, messages, cl) or None
    except net.SourceError as exc:
        return {"note": f"{str(exc).replace(url, config.redact_url(url))} Passages only.",
                "local": ollama.is_local(url) and not ollama.is_cloud_model(use), "sent_to_ollama": ["question and passages"]}
    except Exception as exc:  # noqa: BLE001 - passages still answer the question
        return {"note": f"Ollama did not answer ({type(exc).__name__}; is the model {model} pulled?). Passages only.",
                "local": ollama.is_local(url) and not ollama.is_cloud_model(use), "sent_to_ollama": ["question and passages"]}
    cites = rag_index.check_citations(answer, picked)
    out = {"answer": answer, "model": model, "citations_checked": cites, "local": ollama.is_local(url) and not ollama.is_cloud_model(use),
           "sent_to_ollama": ["question and passages" + (" and your notes" if has_notes else "")]}
    if answer and cites["unknown"]:
        out["note"] = f"The answer cites passages {cites['unknown']} that were not given: check it against the passages."
    elif answer and not cites["cited"]:
        out["note"] = "The answer cites no passage: check it against the passages."
    return out


def forget(ref: str) -> bool:
    """Delete the saved text of one paper (its PDF stays in the library folder)."""
    key, _, _ = key_of(ref)
    try:
        _cache_path(key).unlink()
        return True
    except FileNotFoundError:
        return False
