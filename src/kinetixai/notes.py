"""Notes and highlights on papers, kept on this machine.

One owner-only JSON file in your data folder (notes.json). A note belongs to a paper (an arXiv id,
a DOI, a library key or a PDF you read with kx), may point at a page and quote the paper's words,
and has tags and a kind: note, highlight, question or todo. Notes are searched, exported to
Markdown or JSON, fed into `kx read --ask` for that paper and into the local RAG index.
Nothing here is sent anywhere.
"""
from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .resolve import arxiv_id as parse_arxiv_id, base_id, doi as parse_doi

KINDS = ("note", "highlight", "question", "todo")
MAX_TEXT = 10_000
MAX_QUOTE = 2_000
MAX_TAGS = 20
MAX_NOTES = 50_000
MAX_FILE = 64 * 1024 * 1024
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_TAG = re.compile(r"^[\w][\w.\-/]{0,39}$", re.UNICODE)


class NotesError(Exception):
    """A note could not be saved or found. The message is safe to show."""

    def __init__(self, message: str = "", *, not_found: bool = False):
        super().__init__(message)
        self.not_found = not_found


def notes_path() -> Path:
    return config.data_dir() / "notes.json"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(text, limit: int) -> str:
    return _CONTROLS.sub("", str(text or "")).strip()[:limit]


def paper_key(ref: str, *, allow_paths: bool = True) -> str:
    """The key a note is filed under: arxiv:<id>, doi:<doi>, a library key, or a reader file key.
    allow_paths=False (agents): never looks at the filesystem, so a note lookup cannot tell an agent
    whether a file exists."""
    ref = (ref or "").strip()
    if not ref:
        raise NotesError("say which paper the note is for (an arXiv id, a DOI or a library key).")
    aid = parse_arxiv_id(ref)
    if aid:
        return f"arxiv:{base_id(aid)}"
    d = parse_doi(ref)
    if d:
        return f"doi:{d.lower()}"
    if re.fullmatch(r"(?:local|file|arxiv):[\w.\-]{1,120}", ref) or re.fullmatch(r"doi:10\.[\w.\-/:]{1,120}", ref):
        return ref
    if not allow_paths:
        raise NotesError("paper must be an arXiv id, a DOI or a note key (like arxiv:1706.03762).")
    p = Path(ref).expanduser()
    try:
        if p.suffix.lower() == ".pdf" and p.is_file():
            from .reader import key_of
            return key_of(str(p))[0]
    except OSError:
        pass
    try:
        from .library import find
        e = find(ref)
        if e:
            return e["key"]
    except Exception:  # noqa: BLE001 - an unreadable library is not this module's problem
        pass
    msg = f"{ref[:80]!r} is not an arXiv id, DOI, library key or PDF."
    if re.search(r"\.(json|md|markdown|txt|csv)$", ref, re.I):
        msg += " To write to a file, give it with -o, for example: kx notes export -o notes.md"
    raise NotesError(msg)


import contextlib
import os
import threading

_LOCK = threading.Lock()


@contextlib.contextmanager
def _locked():
    """One writer at a time: a lock in this process, and an advisory file lock across processes
    (the CLI and an MCP server can run at once). Best effort where the platform has neither."""
    with _LOCK:
        path = notes_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = path.with_name(path.name + ".lock")
        fd = os.open(lock, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            try:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX)
            except ImportError:  # Windows
                try:
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                except (ImportError, OSError):
                    pass
            yield
        finally:
            try:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
            except ImportError:
                try:
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except (ImportError, OSError):
                    pass
            os.close(fd)


def load() -> list[dict]:
    try:
        raw = config.read_private_bytes(notes_path(), MAX_FILE)
    except config.UnsafeFile as exc:
        raise NotesError(f"notes.json was refused: {exc}")
    if not raw:
        return []
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise NotesError("notes.json is not valid JSON; kx did not change it. Fix or move it, then try again.")
    items = data.get("notes") if isinstance(data, dict) else data
    return [n for n in (items or []) if isinstance(n, dict) and n.get("id") and n.get("paper")]


def save(items: list[dict]) -> Path:
    if len(items) > MAX_NOTES:
        raise NotesError(f"kx keeps at most {MAX_NOTES} notes.")
    path = notes_path()
    text = json.dumps({"version": 1, "notes": items}, ensure_ascii=False, indent=1)
    if len(text.encode("utf-8")) > MAX_FILE:
        # Never write a file that kx could not open again.
        raise NotesError(f"the notes file would pass {MAX_FILE // (1024 * 1024)} MiB; export and remove some notes first.")
    config.write_text_atomic(path, text, private=True)
    return path


_MD = re.compile(r"([\\`*_{}\[\]<>()#+!|~])")


def _md(text) -> str:
    """Escape Markdown and HTML in exported text, so a note or title cannot add links or markup."""
    return _MD.sub(r"\\\1", " ".join(str(text or "").split()))


def _tags(tags) -> list[str]:
    out = []
    for t in tags or []:
        t = _clean(t, 80).strip().lstrip("#")
        if not t:
            continue
        if not _TAG.match(t):
            raise NotesError(f"tag {t[:40]!r} is not valid: use letters, digits, - _ . / (no spaces), up to 40.")
        if t not in out:
            out.append(t)
    if len(out) > MAX_TAGS:
        raise NotesError(f"at most {MAX_TAGS} tags on a note.")
    return out


def add(paper: str, text: str = "", *, page: int | None = None, quote: str | None = None,
        tags: list[str] | None = None, kind: str = "note", source: str = "user") -> dict:
    kind = (kind or "note").lower()
    if kind not in KINDS:
        raise NotesError(f"kind must be one of: {', '.join(KINDS)}.")
    text, quote = _clean(text, MAX_TEXT + 1), _clean(quote, MAX_QUOTE + 1) or None
    if len(text) > MAX_TEXT or (quote and len(quote) > MAX_QUOTE):
        raise NotesError(f"a note is at most {MAX_TEXT} characters and a quote {MAX_QUOTE}.")
    if not text and not quote:
        raise NotesError("a note needs text, a quote (--quote), or both.")
    if page is not None and not 1 <= int(page) <= 10_000:
        raise NotesError("page must be a number from 1.")
    if source not in ("user", "agent"):
        raise NotesError("source must be user or agent.")
    tags_ok = _tags(tags)
    with _locked():
        items = load()
        now = _now()
        note = {"id": "n" + secrets.token_hex(4), "paper": paper_key(paper), "kind": kind, "text": text,
                "quote": quote, "page": int(page) if page else None, "tags": tags_ok, "created": now, "updated": now}
        # A note an AI agent added (MCP notes_add) says so, everywhere it is shown or used.
        if source == "agent":
            note["source"] = "agent"
        items.append(note)
        save(items)
    return note


def get(note_id: str, items: list[dict] | None = None) -> dict:
    items = load() if items is None else items
    n = next((x for x in items if x["id"] == (note_id or "").strip()), None)
    if n is None:
        raise NotesError(f"no note {note_id!r}. See the ids with `kx notes list`.", not_found=True)
    return n


def _edit(note_id: str, *, text: str | None = None, tags: list[str] | None = None, add_tags: list[str] | None = None,
         page: int | None = None, kind: str | None = None) -> dict:
    items = load()
    n = get(note_id, items)
    if text is not None:
        t = _clean(text, MAX_TEXT + 1)
        if len(t) > MAX_TEXT:
            raise NotesError(f"a note is at most {MAX_TEXT} characters.")
        n["text"] = t
    if tags is not None:
        n["tags"] = _tags(tags)
    if add_tags:
        n["tags"] = _tags(list(n.get("tags") or []) + list(add_tags))
    if page is not None:
        n["page"] = int(page) if page else None
    if kind is not None:
        kind = kind.strip().lower()
        if kind not in KINDS:
            raise NotesError(f"kind must be one of: {', '.join(KINDS)}.")
        n["kind"] = kind
    n["updated"] = _now()
    save(items)
    return n


def _remove(note_id: str) -> dict:
    items = load()
    n = get(note_id, items)
    items.remove(n)
    save(items)
    return n


def select(items: list[dict] | None = None, *, paper: str | None = None, tag: str | None = None,
           kind: str | None = None, allow_paths: bool = True) -> list[dict]:
    items = load() if items is None else items
    key = paper_key(paper, allow_paths=allow_paths) if paper else None
    out = [n for n in items if (not key or n["paper"] == key) and (not tag or tag.lstrip("#") in (n.get("tags") or []))
           and (not kind or n.get("kind") == kind)]
    return sorted(out, key=lambda n: (n["paper"], n.get("page") or 0, n["created"]))


def search(query: str, *, paper: str | None = None, limit: int = 20, allow_paths: bool = True) -> list[dict]:
    """Notes whose text, quote or tags hold every word of the query (case-insensitive)."""
    words = [w for w in re.findall(r"\w+", (query or "").lower()) if len(w) > 1]
    if not words:
        raise NotesError("give words to search for.")
    hits = []
    for n in select(paper=paper, allow_paths=allow_paths):
        hay = " ".join([n.get("text") or "", n.get("quote") or "", " ".join(n.get("tags") or [])]).lower()
        if all(w in hay for w in words):
            hits.append(n)
    return hits[:max(1, min(int(limit), 200))]


def for_paper(ref_or_key: str) -> list[dict]:
    try:
        return select(paper=ref_or_key)
    except NotesError:
        return []


def to_markdown(items: list[dict], titles: dict[str, str] | None = None) -> str:
    """Notes grouped by paper, in page order: a file that reads well and pastes into Obsidian, Notion
    or a README."""
    titles = titles or {}
    out = ["# Paper notes", ""]
    by: dict[str, list[dict]] = {}
    for n in items:
        by.setdefault(n["paper"], []).append(n)
    for key, notes in by.items():
        title = titles.get(key)
        out.append(f"## {_md(title)} ({_md(key)})" if title else f"## {_md(key)}")
        if key.startswith("arxiv:"):
            out.append(f"<https://arxiv.org/abs/{key[6:]}>")
        out.append("")
        for n in notes:
            where = f"p. {n['page']}" if n.get("page") else ""
            head = " · ".join(x for x in (n["kind"], where, " ".join("#" + t for t in n.get("tags") or [])) if x)
            by_agent = " · added by an AI agent" if n.get("source") == "agent" else ""
            out.append(f"- **{_md(head)}{by_agent}** `{n['id']}`")
            if n.get("quote"):
                out.append(f"  > {_md(n['quote'])}")
            if n.get("text"):
                for line in n["text"].splitlines() or [""]:
                    out.append(f"  {_md(line)}")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def edit(note_id: str, **kw) -> dict:
    with _locked():
        return _edit(note_id, **kw)


def remove(note_id: str) -> dict:
    with _locked():
        return _remove(note_id)
