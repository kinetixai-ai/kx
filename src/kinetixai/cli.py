"""kx: the KinetixAI command line."""
from __future__ import annotations

import functools
import getpass
import json
import os
import re
import sys
import webbrowser
from pathlib import Path
from typing import List, Optional

import httpx
import typer

from . import __version__, auth, cite as cite_mod, config, doctor as doctor_mod, exitcodes, feeds, library, net, output, services, updates
from . import compare as compare_mod, notes as notes_mod, reader
from .api import ApiError, KinetixApi
from .models import Paper
from .rag import index as rag_index
from .rag.text import MissingExtra
from .resolve import arxiv_id, base_id, doi, resolve
from .sources import aggregate

TYPER_SAFE = {"pretty_exceptions_enable": False, "pretty_exceptions_show_locals": False}
app = typer.Typer(
    **TYPER_SAFE,
    add_completion=True,
    no_args_is_help=True,
    help=(
        "KinetixAI command line: trending research, paper explainers, venues and deadlines, researchers, "
        "papers -> code -> models -> datasets, your Paper Lab, Primers and Atlas, and private Q&A.\n\n"
        "Every command takes --json for scripting. Answers from kinetixai.ai say how old they are and "
        "where they came from. Exit codes: 0 ok, 2 usage, 3 sign-in, 4 plan or quota, 5 network, 6 not found. "
        "Docs: https://kinetixai.ai/cli/"
    ),
)
config_app = typer.Typer(**TYPER_SAFE, no_args_is_help=True, help="View or change settings.")
library_app = typer.Typer(**TYPER_SAFE, no_args_is_help=True, help="Your local paper library (stored on this machine).")
rag_app = typer.Typer(**TYPER_SAFE, no_args_is_help=True, help="Private question answering over your library, on this machine.")
venues_app = typer.Typer(**TYPER_SAFE, no_args_is_help=True,
                         help="AI conferences: next deadlines with countdowns, and venue details (dated, with sources).")
authors_app = typer.Typer(**TYPER_SAFE, no_args_is_help=True,
                          help="Researchers by name or ORCID iD, and their recent work (OpenAlex).")
primers_app = typer.Typer(**TYPER_SAFE, no_args_is_help=True, help="KinetixAI Primers: the catalogue and previews.")
atlas_app = typer.Typer(**TYPER_SAFE, no_args_is_help=True, help="KinetixAI Atlas: 50-page subject guides, catalogue and previews.")
lab_app = typer.Typer(**TYPER_SAFE, no_args_is_help=True,
                      help="My Paper Lab: turn any paper link into a study lab (paid plans; needs kx login).")
cache_app = typer.Typer(**TYPER_SAFE, no_args_is_help=True,
                        help="The saved copies of kinetixai.ai data that keep kx working offline.")
notes_app = typer.Typer(**TYPER_SAFE, no_args_is_help=True,
                        help="Your notes and highlights on papers, kept on this machine (searchable, exportable, used by kx read --ask).")
app.add_typer(config_app, name="config")
app.add_typer(library_app, name="library")
app.add_typer(rag_app, name="rag")
app.add_typer(venues_app, name="venues")
app.add_typer(authors_app, name="authors")
app.add_typer(primers_app, name="primers")
app.add_typer(atlas_app, name="atlas")
app.add_typer(lab_app, name="lab")
app.add_typer(cache_app, name="cache")
app.add_typer(notes_app, name="notes")

JSON = typer.Option(False, "--json", help="Machine-readable JSON on stdout.")
OFFLINE = typer.Option(False, "--offline", help="Use the copy saved on this machine; no network.")
REFRESH = typer.Option(False, "--refresh", help="Ask kinetixai.ai for the newest copy now.")
UA = net.UA  # kept for backwards compatibility


def _client(endpoint: str | None = None) -> httpx.Client:
    """For a loopback KinetixAI endpoint (development), never use a proxy:
    the request carries the bearer token."""
    from .urls import is_loopback
    caps = {"max_bytes": API_MAX_BYTES, "deadline": API_DEADLINE} if endpoint else {}
    if endpoint and is_loopback(endpoint):
        return net.client(direct=True, **caps)
    return net.client(**caps)


API_MAX_BYTES = 16 * 1024 * 1024  # a KinetixAI API answer
MAX_ARG_CHARS = 8192              # any one command-line argument
API_DEADLINE = 300.0              # seconds in total for one API call


def handled(fn):
    """Turn expected failures into one clear line on stderr and a stable exit
    code (see exitcodes.py): never a traceback."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ApiError as exc:
            output.error(str(exc))
            if exc.retry_after:
                output.err.print(f"[dim]Try again in about {_human_wait(exc.retry_after)}.[/dim]")
            if exc.upgrade_url:
                output.err.print(f"[dim]Plans: {output.escape(exc.upgrade_url)}[/dim]")
            raise typer.Exit(code=exitcodes.for_status(exc.status))
        except net.SourceError as exc:
            output.error(str(exc))
            raise typer.Exit(code=exitcodes.NOT_FOUND if exc.status == 404 else exitcodes.NETWORK)
        except ValueError as exc:
            output.error(str(exc))
            raise typer.Exit(code=exitcodes.USAGE)
        except (notes_mod.NotesError, reader.ReaderError, compare_mod.CompareError) as exc:
            output.error(str(exc))
            raise typer.Exit(code=exitcodes.NOT_FOUND if getattr(exc, "not_found", False) else exitcodes.ERROR)
        except (library.LibraryError, rag_index.RagError, MissingExtra) as exc:
            output.error(str(exc))
            raise typer.Exit(code=exitcodes.ERROR)
        except httpx.InvalidURL:
            output.error("that input cannot be used in a web address (too long or not valid).")
            raise typer.Exit(code=exitcodes.USAGE)
        except OSError as exc:
            # Only the reason, never the (possibly long or private) file name.
            output.error(f"could not use that file or name: {exc.strerror or type(exc).__name__}.")
            raise typer.Exit(code=exitcodes.ERROR)
        except (typer.Exit, typer.Abort, KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001 - the last resort: one line, never a traceback
            if hasattr(exc, "exit_code") or os.environ.get("KX_DEBUG", "").strip() not in ("", "0"):
                raise  # typer/click usage errors keep their own message and code
            output.error(f"kx hit an unexpected problem ({type(exc).__name__}). Run it again with "
                         "KX_DEBUG=1 to see details, and `kx diagnostics` for a bug report.")
            raise typer.Exit(code=exitcodes.ERROR)
    return wrapper


def _human_wait(secs: int) -> str:
    if secs >= 3600:
        return f"{round(secs / 3600)} h"
    if secs >= 60:
        return f"{round(secs / 60)} min"
    return f"{secs} s"


def _offline(flag: bool) -> bool:
    return flag or feeds.env_offline()


def _interactive() -> bool:
    if os.environ.get("KX_NON_INTERACTIVE", "").strip() not in ("", "0") or os.environ.get("CI"):
        return False
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _open(url: str) -> None:
    # Links come from feeds and third-party records: only a web page is opened, never a file://,
    # javascript: or custom-scheme link.
    if not re.fullmatch(r"https?://[^\s\x00-\x1f\x7f]+", str(url or ""), re.IGNORECASE):
        output.error("kx opens only http(s) links; this one was not opened.")
        return
    output.err.print(f"[dim]opening {output.escape(url)}[/dim]")
    webbrowser.open(url)


def _version_cb(value: bool) -> None:
    if value:
        output.console.print(f"kx {__version__}")
        raise typer.Exit()


@app.callback()
def main_options(
    version_: bool = typer.Option(False, "--version", "-V", callback=_version_cb, is_eager=True,
                                  help="Print the version and exit."),
) -> None:
    pass


@app.command()
def version(json_out: bool = JSON) -> None:
    """Print the kx version."""
    if json_out:
        output.emit_json({"version": __version__, "python": sys.version.split()[0], "platform": sys.platform})
    else:
        output.console.print(f"kx {__version__}")


@app.command()
def doctor(
    offline: bool = typer.Option(False, "--offline",
                                 help="No network contact: skip the network checks and any non-local Ollama "
                                      "(a local Ollama is still checked)."),
    strict: bool = typer.Option(False, "--strict", "--exit-code",
                                help="Exit 1 when a check fails (Python version, library file, network). "
                                     "Without it, doctor always exits 0."),
    json_out: bool = JSON,
) -> None:
    """Check Python, paths, login, optional extras, Ollama and network reachability."""
    ch = doctor_mod.run(offline=offline)
    if json_out:
        output.emit_json(ch)
    else:
        output.doctor(ch)
    if strict and ch["failed"]:
        output.error("failed: " + ", ".join(ch["failed"]))
        raise typer.Exit(code=1)


# ── Papers ────────────────────────────────────────────────────────────────

@app.command()
def search(
    query: str = typer.Argument(..., metavar="QUERY", help="What to search for."),
    limit: int = typer.Option(None, "--limit", "-n", min=1, max=100, help="Max results per source."),
    source: str = typer.Option("all", "--source", "-s",
                               help="all (arXiv + OpenAlex) | arxiv | openalex | semantic (opt-in)"),
    json_out: bool = JSON,
    open_: bool = typer.Option(False, "--open", help="Open the top result in a browser."),
) -> None:
    """Search papers across arXiv and OpenAlex (Semantic Scholar only with --source semantic)."""
    if source != "all" and source not in aggregate.SOURCES:
        output.error(f"--source must be one of: all, {', '.join(aggregate.SOURCES)}")
        raise typer.Exit(code=2)
    limit = limit or config.get("limit", 10)
    sources = None if source == "all" else [source]
    with _client() as client:
        papers, warnings = aggregate.search(query, limit, client, sources)
    for w in warnings:
        output.warn(w)
    output.papers(papers, json_out)
    if not papers and warnings:
        raise typer.Exit(code=1)  # every source failed: not the same as "no results"
    if open_ and papers and papers[0].url:
        _open(papers[0].url)


@app.command()
@handled
def scholar(
    query: str = typer.Argument(..., metavar="QUERY", help="Researcher name, ORCID iD or OpenAlex id."),
    limit: int = typer.Option(10, "--limit", "-n", min=1, max=100),
    json_out: bool = JSON,
) -> None:
    """Look up a researcher by name or ORCID iD (same as `kx authors find`)."""
    authors_find(query, limit, json_out)


@app.command()
@handled
def get(
    ident: str = typer.Argument(..., metavar="IDENT", help="arXiv id, DOI, or arXiv / Hugging Face paper URL."),
    pdf: bool = typer.Option(False, "--pdf", help="Also download the PDF if available."),
    out: Path = typer.Option(Path("."), "--out", "-o", help="Directory for the PDF."),
    bibtex: bool = typer.Option(False, "--bibtex", help="Print a BibTeX entry instead."),
    json_out: bool = JSON,
) -> None:
    """Fetch a single paper's metadata (and optionally its PDF)."""
    with _client() as client:
        paper = _resolve(ident, client)
        if paper is None:
            output.error(f"could not resolve '{ident}'.")
            raise typer.Exit(code=1)
        if bibtex:
            text = cite_mod.bibtex(paper.to_dict())
            if json_out:
                output.emit_json({"id": ident, "format": "bibtex", "citation": text})
            else:
                print(text)
        elif json_out and not pdf:
            output.emit_json(paper.to_dict())
        elif not json_out:
            output.paper_detail(paper.to_dict())
        if pdf:
            if not paper.pdf_url:
                output.err.print("[yellow]note:[/yellow] no open PDF available.")
                raise typer.Exit(code=2)
            dest = _download(paper, out, client)
            if json_out:
                output.emit_json({**paper.to_dict(), "saved": str(dest)})
            else:
                output.ok(f"Saved {output.escape(str(dest))}")


@app.command()
@handled
def cite(
    ref: str = typer.Argument(..., metavar="REF", help="arXiv id, DOI, or a key / number from `kx library list`."),
    fmt: str = typer.Option("bibtex", "--format", "-f", help="bibtex | apa"),
    json_out: bool = JSON,
) -> None:
    """Print a citation (BibTeX or APA). Uses your library first, then looks it up."""
    if fmt not in cite_mod.FORMATS:
        output.error(f"--format must be one of: {', '.join(cite_mod.FORMATS)}")
        raise typer.Exit(code=2)
    entry = library.find(ref)
    if entry is None:
        with _client() as client:
            p = _resolve(ref, client)
        if p is None:
            output.error(f"'{ref}' is not in your library and could not be looked up.")
            raise typer.Exit(code=1)
        entry = p.to_dict()
    text = cite_mod.format_citation(entry, fmt)
    if json_out:
        output.emit_json({"id": ref, "format": fmt, "citation": text})
    else:
        print(text)



# ── Read, compare and notes ───────────────────────────────────────────────

def _pages(spec: str) -> tuple[int, int | None]:
    m = re.fullmatch(r"\s*(\d{1,4})\s*(?:-\s*(\d{1,4}))?\s*", spec or "")
    if not m:
        raise ValueError("--page takes a page or a range, like 3 or 3-5.")
    return int(m.group(1)), int(m.group(2)) if m.group(2) else None


@app.command()
@handled
def read(
    paper: str = typer.Argument(..., metavar="PAPER", help="arXiv id or link, or the path to a PDF."),
    outline_: bool = typer.Option(False, "--outline", help="The sections, with page numbers."),
    page: Optional[str] = typer.Option(None, "--page", "-p", help="A page or a range (at most 10 pages): 3 or 3-5."),
    section_: Optional[str] = typer.Option(None, "--section", "-s", help="A section by number or name: 3.2, Method."),
    find_: Optional[str] = typer.Option(None, "--find", "-f", help="Every place these words appear, with pages."),
    figures: bool = typer.Option(False, "--figures", help="Figure and table captions, with pages."),
    refs: bool = typer.Option(False, "--refs", help="The reference list, with arXiv ids and DOIs found."),
    ask_: Optional[str] = typer.Option(None, "--ask", "-a", help="Answer a question from this paper, citing pages."),
    k: int = typer.Option(5, "-k", min=1, max=12, help="With --ask: how many passages."),
    no_llm: bool = typer.Option(False, "--no-llm", help="With --ask: passages only, even if Ollama runs."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="With --ask: the Ollama model."),
    refresh: bool = typer.Option(False, "--refresh", help="Download and read the PDF again."),
    offline: bool = OFFLINE,
    json_out: bool = JSON,
) -> None:
    """Read a paper's full text on this machine: an overview, then its outline, pages, sections, words,
    figures, references, or answers to your questions with page citations. The PDF comes from arXiv
    (or your file) and is read locally; nothing about it goes to KinetixAI."""
    modes = [bool(outline_), page is not None, section_ is not None, find_ is not None, figures, refs, ask_ is not None]
    if sum(modes) > 1:
        raise ValueError("use one of --outline, --page, --section, --find, --figures, --refs or --ask at a time.")
    if refresh and _offline(offline):
        raise ValueError("--refresh needs the network; it cannot be used offline (--offline or KX_OFFLINE).")
    doc = reader.open_doc(paper, refresh=refresh, offline=_offline(offline))
    mine = notes_mod.for_paper(doc.key)
    if outline_:
        return output.emit_json({"paper": doc.key, "outline": doc.outline}) if json_out else output.outline(doc.outline)
    if page is not None:
        a, b = _pages(page)
        pages = reader.page_text(doc, a, b)
        return output.emit_json({"paper": doc.key, "pages": pages}) if json_out else output.reader_pages(pages)
    if section_ is not None:
        sec = reader.section(doc, section_)
        return output.emit_json({"paper": doc.key, **sec}) if json_out else output.reader_section(sec)
    if find_ is not None:
        hits = reader.find(doc, find_, limit=50)
        return output.emit_json({"paper": doc.key, "query": find_, "hits": hits}) if json_out else output.reader_find(hits, find_)
    if figures:
        return output.emit_json({"paper": doc.key, "figures": doc.figures}) if json_out else output.reader_figures(doc.figures)
    if refs:
        return output.emit_json({"paper": doc.key, "references": doc.references}) if json_out else output.reader_refs(doc.references)
    if ask_ is not None:
        res = reader.ask(doc, ask_, k=k, llm=not no_llm, model=model, notes=mine)
        return output.emit_json(res) if json_out else output.reader_answer(res)
    if json_out:
        return output.emit_json({**doc.summary(), "outline": doc.outline, "notes": len(mine)})
    output.reader_card(doc, len(mine))


@app.command()
@handled
def compare(
    papers: list[str] = typer.Argument(..., metavar="PAPER...", help="2 to 10 arXiv ids or links."),
    full: bool = typer.Option(False, "--full", help="Also read each paper's full text here: pages for every "
                              "dataset and metric, tables, ablations, code links."),
    offline: bool = OFFLINE,
    refresh: bool = REFRESH,
    json_out: bool = JSON,
) -> None:
    """Compare papers: which datasets and metrics each names, the results that can be set side by side,
    and (with --full) what each paper's full text holds, with pages. From arXiv abstracts by fixed
    rules (kinetixai.ai's compare service, no account needed); --full is read on this machine."""
    if refresh and _offline(offline):
        raise ValueError("--refresh needs the network; it cannot be used offline (--offline or KX_OFFLINE).")
    data = compare_mod.compare(papers, full=full, offline=_offline(offline), refresh=refresh)
    if json_out:
        return output.emit_json(data)
    output.compare_view(data)


@notes_app.command("add")
@handled
def notes_add(
    paper: str = typer.Argument(..., metavar="PAPER", help="arXiv id, DOI, library key or PDF path."),
    text: str = typer.Argument("", metavar="TEXT", help="Your note (Markdown is fine)."),
    page: Optional[int] = typer.Option(None, "--page", "-p", min=1, help="The page it is about."),
    quote: Optional[str] = typer.Option(None, "--quote", "-q", help="The paper's own words you highlight."),
    tag: list[str] = typer.Option([], "--tag", "-t", help="Tag (repeatable)."),
    kind: str = typer.Option("note", "--kind", "-k", help="note | highlight | question | todo"),
    json_out: bool = JSON,
) -> None:
    """Add a note, highlight, question or todo to a paper."""
    n = notes_mod.add(paper, text, page=page, quote=quote, tags=tag, kind=kind)
    if json_out:
        return output.emit_json(n)
    output.ok(f"Added {output.escape(n['id'])}  {output.escape(n['paper'])}"
                         + (f"  p. {n['page']}" if n.get("page") else ""))


@notes_app.command("list")
@handled
def notes_list(
    paper: Optional[str] = typer.Argument(None, metavar="[PAPER]", help="Only this paper's notes."),
    tag: Optional[str] = typer.Option(None, "--tag", "-t"),
    kind: Optional[str] = typer.Option(None, "--kind", "-k"),
    json_out: bool = JSON,
) -> None:
    """Your notes, by paper and page."""
    items = notes_mod.select(paper=paper, tag=tag, kind=kind)
    if json_out:
        return output.emit_json({"notes": items, "count": len(items)})
    output.notes_table(items)


@notes_app.command("show")
@handled
def notes_show(note_id: str = typer.Argument(..., metavar="ID"), json_out: bool = JSON) -> None:
    """One note in full."""
    n = notes_mod.get(note_id)
    return output.emit_json(n) if json_out else output.note_detail(n)


@notes_app.command("search")
@handled
def notes_search(
    words: list[str] = typer.Argument(..., metavar="WORDS..."),
    paper: Optional[str] = typer.Option(None, "--paper"),
    json_out: bool = JSON,
) -> None:
    """Notes holding every one of these words (in the text, quote or tags)."""
    words = " ".join(words)
    hits = notes_mod.search(words, paper=paper)
    return output.emit_json({"query": words, "notes": hits}) if json_out else output.notes_table(hits)


@notes_app.command("edit")
@handled
def notes_edit(
    note_id: str = typer.Argument(..., metavar="ID"),
    text: Optional[str] = typer.Argument(None, metavar="[TEXT]", help="The new text."),
    tag: list[str] = typer.Option([], "--tag", "-t", help="Add a tag (repeatable)."),
    page: Optional[int] = typer.Option(None, "--page", "-p", min=0, help="Change the page (0 clears it)."),
    kind: Optional[str] = typer.Option(None, "--kind", "-k"),
    json_out: bool = JSON,
) -> None:
    """Change a note's text, tags, page or kind."""
    n = notes_mod.edit(note_id, text=text, add_tags=tag, page=page, kind=kind)
    return output.emit_json(n) if json_out else output.note_detail(n)


@notes_app.command("rm")
@handled
def notes_rm(note_id: str = typer.Argument(..., metavar="ID"), json_out: bool = JSON) -> None:
    """Delete a note."""
    n = notes_mod.remove(note_id)
    if json_out:
        return output.emit_json({"removed": n})
    output.ok(f"Removed {output.escape(n['id'])}")


def _write_owner_only(path: Path, text: str) -> None:
    """A file the user named, created owner-only (0600) through a fresh temp file; its folder's
    permissions are left as they are."""
    import os as _os
    tmp = path.with_name(f".{path.name}.{_os.getpid()}.tmp")
    fd = _os.open(tmp, _os.O_WRONLY | _os.O_CREAT | _os.O_EXCL | getattr(_os, "O_BINARY", 0), 0o600)
    try:
        with _os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        _os.replace(tmp, path)
    except BaseException:
        try:
            _os.unlink(tmp)
        except OSError:
            pass
        raise


@notes_app.command("export")
@handled
def notes_export(
    paper: Optional[str] = typer.Argument(None, metavar="[PAPER]"),
    fmt: Optional[str] = typer.Option(None, "--format", "-f",
                                      help="md | json (default: from the --out file's extension, else md)"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write to a file instead of stdout."),
) -> None:
    """Export notes as Markdown (grouped by paper, in page order; pastes into Obsidian or Notion) or JSON."""
    suffix = Path(out).suffix.lower() if out else ""
    by_name = {".json": "json", ".md": "md", ".markdown": "md"}.get(suffix)
    if fmt is None:
        fmt = by_name or "md"
    fmt = fmt.strip().lower()
    if fmt not in ("md", "json"):
        raise ValueError("--format must be md or json.")
    if by_name and by_name != fmt:
        output.warn(f"writing {fmt} to a file named {suffix}; use -f {by_name} or another file name if that is not what you meant.")
    items = notes_mod.select(paper=paper)
    titles = {e["key"]: e.get("title") for e in library.load() if e.get("title")}
    for n in items:
        if n["paper"] not in titles:
            cached = reader._load_cached(n["paper"])
            if cached and cached.title:
                titles[n["paper"]] = cached.title
    text = notes_mod.to_markdown(items, titles) if fmt == "md" else json.dumps({"notes": items}, ensure_ascii=False, indent=1)
    if out:
        _write_owner_only(Path(out).expanduser(), text)
        output.ok(f"Wrote {len(items)} note{'' if len(items) == 1 else 's'} ({fmt}) to {output.escape(output.tidy_path(out))}")
    else:
        print(output.clean(text))  # titles can come from a PDF's metadata: no terminal codes


# ── Code, models, datasets ────────────────────────────────────────────────

def _warn_all(data: dict) -> None:
    for w in data.get("warnings") or []:
        output.warn(w)


@app.command()
@handled
def code(
    paper: str = typer.Argument(..., metavar="PAPER", help="arXiv id or URL (best), or free text."),
    limit: int = typer.Option(10, "--limit", "-n", min=1, max=100),
    json_out: bool = JSON,
) -> None:
    """Find code for a paper: the authors' repo (via Hugging Face) and GitHub implementations by stars."""
    data = services.find_code(paper, limit)
    _warn_all(data)
    if json_out:
        output.emit_json(data)
    else:
        if not data["arxiv_id"]:
            output.err.print("[dim]Tip: pass an arXiv id (e.g. 2205.14135) for exact matches.[/dim]")
        output.repos(data)
    if not data["repos"] and data["warnings"]:
        raise typer.Exit(code=1)


@app.command()
@handled
def models(
    query: str = typer.Argument(..., metavar="QUERY", help="Search text, or an arXiv id for models that cite the paper."),
    limit: int = typer.Option(10, "--limit", "-n", min=1, max=100),
    sort: str = typer.Option("downloads", "--sort", help="downloads | likes | trending | updated"),
    task: Optional[str] = typer.Option(None, "--task", help="Pipeline tag, e.g. text-generation."),
    json_out: bool = JSON,
) -> None:
    """Find Hugging Face models (downloads, likes, license)."""
    data = services.find_models(query, limit, sort=sort, task=task)
    _warn_all(data)
    if json_out:
        output.emit_json(data)
    else:
        output.hub(data["models"], "models")
    if not data["models"] and data["warnings"]:
        raise typer.Exit(code=1)


@app.command()
@handled
def datasets(
    query: str = typer.Argument(..., metavar="QUERY", help="Search text, or an arXiv id for datasets that cite the paper."),
    limit: int = typer.Option(10, "--limit", "-n", min=1, max=100),
    sort: str = typer.Option("downloads", "--sort", help="downloads | likes | trending | updated"),
    json_out: bool = JSON,
) -> None:
    """Find Hugging Face datasets (downloads, likes, license)."""
    data = services.find_datasets(query, limit, sort=sort)
    _warn_all(data)
    if json_out:
        output.emit_json(data)
    else:
        output.hub(data["datasets"], "datasets")
    if not data["datasets"] and data["warnings"]:
        raise typer.Exit(code=1)


# ── Account ───────────────────────────────────────────────────────────────

def _endpoint(override: str | None = None) -> str:
    if override:
        try:
            return config.validate("endpoint", override)
        except ValueError as exc:
            output.error(str(exc))
            raise typer.Exit(code=2)
    ep = config.get("endpoint").rstrip("/")
    # Fail closed: never send the token or a question to the public default when
    # the endpoint the user configured, or the whole settings file, was refused.
    # A valid KINETIXAI_ENDPOINT still wins (it was set on purpose for this run).
    refused = config.endpoint_refusal()
    if not refused and config.refusal() and not os.environ.get("KINETIXAI_ENDPOINT"):
        refused = config.refusal()
    if refused:
        output.error(f"{refused} (see the warning above), so kx will not use {config.DEFAULTS['endpoint']} "
                     "in its place. Nothing was sent. Fix the settings file, or pass --endpoint.")
        raise typer.Exit(code=2)
    return ep


@app.command()
@handled
def login(
    token_stdin: bool = typer.Option(False, "--token-stdin", help="Read the token from stdin (for scripts)."),
    endpoint: Optional[str] = typer.Option(None, "--endpoint", help="Override the configured endpoint."),
    json_out: bool = JSON,
) -> None:
    """Sign in with a personal API token from /account/tokens/."""
    ep = _endpoint(endpoint)
    auth.check_store()  # a refused token file stops here: nothing is sent, nothing replaced
    if token_stdin:
        token = sys.stdin.readline().strip()
    elif auth.env_token_refused(ep):
        output.error(f"KX_TOKEN is not sent to {config.redact_url(ep)}: it goes only to https://kinetixai.ai, "
                     "a loopback endpoint, or the endpoint named in KX_TOKEN_ENDPOINT. Set KX_TOKEN_ENDPOINT "
                     "to this endpoint if you meant it, or use --token-stdin.")
        raise typer.Exit(code=exitcodes.USAGE)
    elif auth.env_token(ep):
        token = auth.env_token(ep)
    elif not _interactive():
        output.error("no token given and kx cannot prompt here. Use --token-stdin or set KX_TOKEN.")
        raise typer.Exit(code=exitcodes.USAGE)
    else:
        output.err.print(f"Create a token at {config.redact_url(ep)}/account/tokens/ and paste it below (input is hidden).")
        token = getpass.getpass("Token: ").strip()
    if not auth.valid(token):
        output.error("that does not look like a KinetixAI token (they start with kx_).")
        raise typer.Exit(code=exitcodes.USAGE)
    with _client(ep) as client:
        user = KinetixApi(ep, client, token).me()
    if not user:
        output.error("the token was not accepted (revoked, expired, or for another endpoint).")
        raise typer.Exit(code=exitcodes.AUTH)
    where = auth.save(ep, token)
    store = "keyring" if where == "keyring" else "file"
    if json_out:
        output.emit_json({"ok": True, "endpoint": config.redact_url(ep), "email": user.get("email"), "store": store,
                          "path": None if store == "keyring" else where})
    else:
        output.console.print(f"[green]Logged in[/green] to {config.redact_url(ep)} as [bold]{user.get('email')}[/bold].")
        output.console.print(f"[dim]Token saved in {'your OS keyring' if store == 'keyring' else where}.[/dim]")


@app.command()
@handled
def logout(
    local: bool = typer.Option(False, "--local", help="Only forget the token here; do not revoke it."),
    endpoint: Optional[str] = typer.Option(None, "--endpoint"),
    json_out: bool = JSON,
) -> None:
    """Revoke this machine's token and forget it.

    Exits 1, saying exactly what is left, whenever a token may still be valid
    or still stored. With KX_TOKEN set, that token is revoked; a different
    stored token is left alone (unset KX_TOKEN and run logout again)."""
    ep = _endpoint(endpoint)
    env_token = auth.env_token(ep)
    problems: list[str] = []
    notes: list[str] = []
    if os.environ.get("KX_NO_KEYRING") == "1":
        notes.append("KX_NO_KEYRING=1 is set, so the keyring was not checked.")
    try:
        stored, where = auth.load_stored(ep)
    except (auth.StoreError, auth.CredentialsRefused) as exc:
        stored, where = None, None
        problems.append(f"{str(exc).split('. kx will')[0]}; nothing was revoked or removed")
    token = env_token or stored
    revoked = False
    if token and not local and not problems:
        try:
            with _client(ep) as client:
                KinetixApi(ep, client, token).revoke_current()
            revoked = True
        except ApiError as exc:
            if exc.status == 401:  # the server no longer knows the token: not valid there
                revoked = True
            else:
                problems.append(f"could not confirm the token was revoked on the server ({str(exc).rstrip('.')});"
                                f" it may still be valid. Revoke it at {config.redact_url(ep)}/account/tokens/")
    removed = False
    if stored and not (env_token and env_token != stored):
        try:
            auth.remove_stored(ep, where)
            removed = True
        except (auth.StoreError, auth.CredentialsRefused) as exc:
            what = str(exc).split(". kx will")[0]
            problems.append(f"the stored token: {what}" if what.startswith("it was removed") else
                            f"the stored token could not be removed: {what}")
    elif stored:
        problems.append(f"a different token is stored in the {where} for this endpoint; it was not revoked or "
                        "removed. Unset KX_TOKEN and run `kx logout` again")
    revoked_which = ("KX_TOKEN" if env_token else where) if revoked else None
    if env_token:
        notes.append(("The token in KX_TOKEN was revoked, but " if revoked else "")
                     + "KX_TOKEN is still set in your environment; unset it.")
    if json_out:
        output.emit_json({"ok": not problems, "endpoint": config.redact_url(ep), "revoked": revoked,
                          "revoked_token": revoked_which, "removed": removed, "problems": problems,
                          "notes": notes})
    else:
        for n in notes:
            output.warn(n)
        for p in problems:
            output.err.print(f"error: {p}.", soft_wrap=True, markup=False)
        if not problems:
            if not token:
                output.console.print("Not logged in.")
            else:
                output.console.print("[green]Logged out.[/green]"
                                     + ((" Revoked the token in KX_TOKEN." if env_token else " Token revoked.")
                                        if revoked else "")
                                     + (" Stored token removed." if removed else ""))
    if problems:
        raise typer.Exit(code=1)


@app.command()
@handled
def whoami(
    endpoint: Optional[str] = typer.Option(None, "--endpoint"),
    json_out: bool = JSON,
) -> None:
    """Show who you are signed in as."""
    ep = _endpoint(endpoint)
    token = auth.load(ep)
    if not token:
        if json_out:
            output.emit_json({"endpoint": config.redact_url(ep), "user": None})
        else:
            hint = (" KX_TOKEN is set but is not sent to this endpoint; set KX_TOKEN_ENDPOINT to it if you meant it."
                    if auth.env_token_refused(ep) else "")
            output.error(f"not logged in. Create a token at {config.redact_url(ep)}/account/tokens/ and run `kx login`.{hint}")
        raise typer.Exit(code=exitcodes.AUTH)
    with _client(ep) as client:
        user = KinetixApi(ep, client, token).me()
    if json_out:
        output.emit_json({"endpoint": config.redact_url(ep), "user": user, "token_source": auth.source(ep)})
        if not user:
            raise typer.Exit(code=exitcodes.AUTH)
        return
    if not user:
        output.error("your token is no longer valid (revoked or expired). Run `kx login` again.")
        raise typer.Exit(code=exitcodes.AUTH)
    output.console.print(f"[bold]{user.get('email')}[/bold]" + (f"  ({user['name']})" if user.get("name") else ""))
    access = user.get("access") or {}
    plan = access.get("label") or (user.get("plan") or "free").title()
    output.console.print(f"[dim]Plan:[/dim] {plan}   [dim]Endpoint:[/dim] {config.redact_url(ep)}")


@app.command()
@handled
def ask(
    question: str = typer.Argument(..., metavar="QUESTION", help="Your question for KinetixAI."),
    json_out: bool = JSON,
) -> None:
    """Ask KinetixAI and get a grounded, cited answer (uses your account when logged in)."""
    ep = _endpoint()
    token = auth.load(ep)
    with _client(ep) as client:
        data = KinetixApi(ep, client, token).ask(question)
    output.answer(data, json_out)


# ── Research Radar, explainer, venues, researchers ────────────────────────

@app.command()
@handled
def radar(
    query: Optional[str] = typer.Argument(None, metavar="[WORDS]", help="Only papers whose title, abstract or authors contain these words."),
    area: Optional[str] = typer.Option(None, "--area", "-a", help="One research area id (see --areas)."),
    limit: int = typer.Option(20, "--limit", "-n", min=1, max=100),
    list_areas: bool = typer.Option(False, "--areas", help="List the research areas with paper counts."),
    open_: Optional[int] = typer.Option(None, "--open", metavar="N", help="Open paper N on arXiv."),
    offline: bool = OFFLINE,
    refresh: bool = REFRESH,
    json_out: bool = JSON,
) -> None:
    """Trending AI papers from the KinetixAI Research Radar, sorted into research areas (refreshed every 12 h)."""
    if list_areas:
        res = services.radar_areas(offline=_offline(offline), refresh=refresh)
        if json_out:
            output.emit_json(_strip(res))
        else:
            output.areas(res)
            output.asof(res)
        return
    res = services.trending(area, query, limit, offline=_offline(offline), refresh=refresh)
    if json_out:
        output.emit_json(_strip(res, drop=("areas",)))
    else:
        output.radar(res)
        output.asof(res)
    if open_:
        if not 1 <= open_ <= len(res["data"]):
            output.error(f"--open must be between 1 and {len(res['data'])}.")
            raise typer.Exit(code=exitcodes.USAGE)
        _open(res["data"][open_ - 1]["arxiv_url"])


@app.command("trending", hidden=True)
@handled
def trending_alias(
    query: Optional[str] = typer.Argument(None),
    area: Optional[str] = typer.Option(None, "--area", "-a"),
    limit: int = typer.Option(20, "--limit", "-n", min=1, max=100),
    offline: bool = OFFLINE, refresh: bool = REFRESH, json_out: bool = JSON,
) -> None:
    """Same as kx radar."""
    radar(query, area, limit, False, None, offline, refresh, json_out)


@app.command()
@handled
def explain(
    paper: str = typer.Argument(..., metavar="PAPER", help="arXiv id or link."),
    lens: Optional[str] = typer.Option(None, "--for", help="Show one reader view: student, engineer, researcher, teacher, leader."),
    open_: bool = typer.Option(False, "--open", help="Also open the full explainer (3D map) in the browser."),
    json_out: bool = JSON,
) -> None:
    """A plain-language brief of any arXiv paper: problem, method, results, limits, open questions and what to try."""
    aid = arxiv_id(paper)
    if not aid:
        output.error("give an arXiv id or link, like 1706.03762 or https://arxiv.org/abs/1706.03762.")
        raise typer.Exit(code=exitcodes.USAGE)
    lenses = ("student", "engineer", "researcher", "teacher", "leader")
    if lens and lens not in lenses:
        output.error(f"--for must be one of: {', '.join(lenses)}")
        raise typer.Exit(code=exitcodes.USAGE)
    ep = _endpoint()
    with _client(ep) as client:
        data = KinetixApi(ep, client).explain(base_id(aid))
    if base_id(str(data.get("arxivId") or "")) != base_id(aid):
        output.error(f"the endpoint returned a brief for a different paper than {base_id(aid)}; kx does not show it.")
        raise typer.Exit(code=exitcodes.ERROR)
    data.pop("ok", None)
    if lens:
        b = data.get("brief") or {}
        b["lenses"] = {lens: (b.get("lenses") or {}).get(lens)}
    url = f"{ep}/paper/explain/?arxiv={base_id(aid)}"
    if json_out:
        output.emit_json({**data, "grounding": services.grounding_of(data, base_id(aid)) or "unknown", "explainer_url": url})
    else:
        output.explain(data)
    if open_:
        _open(url)


@venues_app.command("deadlines")
@handled
def venues_deadlines(
    within: int = typer.Option(90, "--within", "-w", min=0, max=730, help="Only deadlines in the next N days."),
    tag: Optional[str] = typer.Option(None, "--tag", "-t", help="Topic, e.g. NLP, Vision, Security, Systems."),
    rank: Optional[str] = typer.Option(None, "--rank", help="CORE rank: A*, A, B."),
    limit: int = typer.Option(30, "--limit", "-n", min=1, max=200),
    offline: bool = OFFLINE, refresh: bool = REFRESH, json_out: bool = JSON,
) -> None:
    """Upcoming submission deadlines, soonest first, with days left and the source of each date."""
    res = services.venues(tag=tag, rank=rank, within_days=within, limit=limit,
                          offline=_offline(offline), refresh=refresh)
    if json_out:
        output.emit_json(_strip(res))
    else:
        output.venues(res)
        output.asof(res)


@venues_app.command("list")
@handled
def venues_list(
    query: Optional[str] = typer.Argument(None, metavar="[WORDS]", help="Match the name, acronym or topics."),
    tag: Optional[str] = typer.Option(None, "--tag", "-t"),
    rank: Optional[str] = typer.Option(None, "--rank"),
    include_passed: bool = typer.Option(False, "--all", help="Include venues whose last deadline has passed."),
    limit: int = typer.Option(100, "--limit", "-n", min=1, max=200),
    offline: bool = OFFLINE, refresh: bool = REFRESH, json_out: bool = JSON,
) -> None:
    """Every venue KinetixAI tracks, with its next deadline when one is announced."""
    res = services.venues(query=query, tag=tag, rank=rank, include_passed=include_passed, limit=limit,
                          offline=_offline(offline), refresh=refresh)
    if json_out:
        output.emit_json(_strip(res))
    else:
        output.venues(res)
        output.asof(res)


@venues_app.command("show")
@handled
def venues_show(
    venue: str = typer.Argument(..., metavar="VENUE", help="Acronym or id, e.g. NeurIPS."),
    open_: bool = typer.Option(False, "--open", help="Open the call for papers."),
    offline: bool = OFFLINE, refresh: bool = REFRESH, json_out: bool = JSON,
) -> None:
    """One venue: deadline (with time zone and source), dates, location, topics and links."""
    res = services.venue(venue, offline=_offline(offline), refresh=refresh)
    if not res["data"]:
        output.error(f"no venue called {venue!r}. Try: kx venues list {venue}")
        raise typer.Exit(code=exitcodes.NOT_FOUND)
    if json_out:
        output.emit_json(_strip(res))
    else:
        output.venue_detail(res["data"][0])
        output.asof(res)
    if open_:
        v = res["data"][0]
        _open((v.get("next") or {}).get("cfp_url") or v.get("url"))


@authors_app.command("find")
@handled
def authors_find(
    query: str = typer.Argument(..., metavar="QUERY", help="Name, ORCID iD (0000-0002-...) or OpenAlex id (A...)."),
    limit: int = typer.Option(10, "--limit", "-n", min=1, max=100),
    json_out: bool = JSON,
) -> None:
    """Find researchers: affiliation, works, citations, h-index and topics, with ORCID iDs where known."""
    if "scholar.google" in query:
        output.err.print("[yellow]note:[/yellow] Google Scholar has no public API. Search by name or ORCID iD instead.")
        raise typer.Exit(code=exitcodes.USAGE)
    res = services.find_researchers(query, limit)
    if json_out:
        output.emit_json(res)
        return
    from .models import Researcher
    output.researchers([Researcher(**{k: v for k, v in r.items() if k != "orcid_url"}) for r in res["researchers"]], False)
    output.err.print(f"[dim]source: OpenAlex (openalex.org), looked up {output._when(res['fetched_at'])}[/dim]")


@authors_app.command("works")
@handled
def authors_works(
    who: str = typer.Argument(..., metavar="WHO", help="OpenAlex id (A...), ORCID iD or a name (first match)."),
    limit: int = typer.Option(10, "--limit", "-n", min=1, max=100),
    json_out: bool = JSON,
) -> None:
    """A researcher's most recent works."""
    res = services.researcher_works(who, limit)
    if not res["researcher"]:
        output.error(f"no researcher found for {who!r}.")
        raise typer.Exit(code=exitcodes.NOT_FOUND)
    if json_out:
        output.emit_json(res)
        return
    output.works(res)
    output.err.print(f"[dim]source: OpenAlex (openalex.org), looked up {output._when(res['fetched_at'])}[/dim]")


# ── Primers and Atlas ─────────────────────────────────────────────────────

def _catalogue_cmds(kind: str, group_app: typer.Typer, group_flag: str, group_help: str) -> None:
    name = "Primers" if kind == "primers" else "Atlas"

    @group_app.command("list", help=f"The {name} catalogue, filtered by words, {group_flag[2:]} or level.")
    @handled
    def _list(
        query: Optional[str] = typer.Argument(None, metavar="[WORDS]", help="Match title, subtitle or tags."),
        group: Optional[str] = typer.Option(None, group_flag, help=group_help),
        level: Optional[str] = typer.Option(None, "--level", help="e.g. Core, Advanced, Research."),
        limit: int = typer.Option(0, "--limit", "-n", min=0, help="Show at most N (0 = all)."),
        offline: bool = OFFLINE, refresh: bool = REFRESH, json_out: bool = JSON,
    ) -> None:
        res = services.catalogue(kind, query, group, level, offline=_offline(offline), refresh=refresh)
        if limit:
            res["data"] = res["data"][:limit]
            res["count"] = len(res["data"])
        if json_out:
            output.emit_json(_strip(res))
        else:
            output.catalogue(kind, res)
            output.asof(res)

    @group_app.command("show", help="Details, pages, price and the link to read it (first 2 pages free).")
    @handled
    def _show(
        slug: str = typer.Argument(..., metavar="SLUG", help=f"From `kx {kind} list`."),
        open_: bool = typer.Option(False, "--open", help="Open it on kinetixai.ai."),
        offline: bool = OFFLINE, refresh: bool = REFRESH, json_out: bool = JSON,
    ) -> None:
        res = services.catalogue_item(kind, slug, offline=_offline(offline), refresh=refresh)
        if not res["data"]:
            output.error(f"no {name} entry called {slug!r}. Try: kx {kind} list")
            raise typer.Exit(code=exitcodes.NOT_FOUND)
        if json_out:
            output.emit_json(_strip(res))
        else:
            output.catalogue_detail(kind, res["data"][0])
        if open_:
            _open(res["data"][0]["url"])


_catalogue_cmds("primers", primers_app, "--category", "Category, e.g. mlops, gpu, rag.")
_catalogue_cmds("atlas", atlas_app, "--track",
                "Track id: foundations, vision-language, advanced, gpu-systems, agents-security, research.")


# ── My Paper Lab ──────────────────────────────────────────────────────────

def _lab_api(client: httpx.Client, ep: str) -> tuple[KinetixApi, str]:
    token = auth.load(ep)
    if not token:
        output.error(f"My Paper Lab needs your account. Create a token at {config.redact_url(ep)}/account/tokens/ and run `kx login`.")
        raise typer.Exit(code=exitcodes.AUTH)
    return KinetixApi(ep, client, token), ep


@lab_app.command("list")
@handled
def lab_list(json_out: bool = JSON) -> None:
    """Your saved papers, your plan and how many new papers you have left this period."""
    lab_ep = _endpoint()
    with _client(lab_ep) as client:
        api, _ = _lab_api(client, lab_ep)
        data = api.lab_list()
    data.pop("ok", None)
    if json_out:
        output.emit_json(data)
    else:
        output.lab_list(data)


@lab_app.command("add")
@handled
def lab_add(
    link: str = typer.Argument(..., metavar="LINK", help="arXiv, OpenReview, DOI or conference paper link."),
    open_: bool = typer.Option(False, "--open", help="Open the 3D lab in the browser when it is ready."),
    json_out: bool = JSON,
) -> None:
    """Add a paper and build its lab (story, math, gaps, flashcards). Papers already built are instant and free."""
    lab_ep = _endpoint()
    with _client(lab_ep) as client:
        api, ep = _lab_api(client, lab_ep)
        if not json_out:
            output.err.print("[dim]Building the lab. A paper nobody has opened yet can take up to two minutes...[/dim]")
        data = api.lab_add(link)
    data.pop("ok", None)
    if json_out:
        output.emit_json(data)
    else:
        output.lab_detail(data, ep)
    if open_ and data.get("key"):
        _open(f"{ep}/workspace/paper/?key={data['key']}")


@lab_app.command("show")
@handled
def lab_show(
    key: str = typer.Argument(..., metavar="KEY", help="From `kx lab list`, e.g. arxiv:1706.03762."),
    open_: bool = typer.Option(False, "--open", help="Open the 3D lab in the browser."),
    json_out: bool = JSON,
) -> None:
    """One saved paper's lab."""
    lab_ep = _endpoint()
    with _client(lab_ep) as client:
        api, ep = _lab_api(client, lab_ep)
        data = api.lab_get(key)
    data.pop("ok", None)
    if json_out:
        output.emit_json(data)
    else:
        output.lab_detail(data, ep)
    if open_:
        _open(f"{ep}/workspace/paper/?key={key}")


@lab_app.command("remove")
@handled
def lab_remove(key: str = typer.Argument(..., metavar="KEY"), json_out: bool = JSON) -> None:
    """Remove a paper from your workspace (does not refund quota)."""
    lab_ep = _endpoint()
    with _client(lab_ep) as client:
        api, _ = _lab_api(client, lab_ep)
        data = api.lab_remove(key)
    if json_out:
        output.emit_json({"removed": data.get("removed", key)})
    else:
        output.ok(f"Removed {output.escape(str(key))}")


# ── Open the site, cache, diagnostics ─────────────────────────────────────

PAGES = {
    "home": "/", "radar": "/research/", "venues": "/conferences/", "explain": "/paper/explain/",
    "lab": "/workspace/papers/", "paper-lab": "/paper-lab/", "primers": "/primers/", "atlas": "/atlas/",
    "careers": "/career-tracks/", "pricing": "/pricing/", "tokens": "/account/tokens/", "account": "/account/",
    "cli": "/cli/", "docs": "/docs/cli/",
}


@app.command("open")
def open_page(
    page: str = typer.Argument("home", metavar="[PAGE]", help=f"One of: {', '.join(PAGES)}."),
) -> None:
    """Open a kinetixai.ai page in your browser."""
    if page not in PAGES:
        output.error(f"unknown page {page!r}. Pages: {', '.join(PAGES)}")
        raise typer.Exit(code=exitcodes.USAGE)
    _open(_endpoint() + PAGES[page])


@cache_app.command("info")
def cache_info(json_out: bool = JSON) -> None:
    """What is saved for each feed, how old its data is, and where."""
    rows = feeds.status()
    if json_out:
        output.emit_json({"path": str(feeds.cache_dir()), "feeds": rows})
        return
    for r in rows:
        if r["cached"]:
            output.console.print(f"{r['feed']:8} {r.get('count') or '':>4} items  data as of {r['as_of'] or 'n/a'}"
                                 f"  saved {r['saved_at']}" + ("  [yellow]stale[/yellow]" if r["stale"] else ""))
        else:
            output.console.print(f"{r['feed']:8} [dim]not saved yet[/dim]")
    output.console.print(f"[dim]{output.escape(output.tidy_path(feeds.cache_dir()))}[/dim]")


@cache_app.command("clear")
def cache_clear(
    everything: bool = typer.Option(False, "--all", help="Every endpoint, not just the current one."),
    json_out: bool = JSON,
) -> None:
    """Delete the saved copies (they are fetched again when needed)."""
    n = feeds.clear(everything=everything)
    if json_out:
        output.emit_json({"removed_files": n})
    else:
        output.ok(f"Cleared {n} files")


@app.command("status")
@handled
def research_status(
    offline: bool = OFFLINE, refresh: bool = REFRESH, json_out: bool = JSON,
) -> None:
    """How current the Research Radar and conference deadlines are, as kinetixai.ai reports it."""
    res = services.research_status(offline=_offline(offline), refresh=refresh)
    if json_out:
        output.emit_json(res)
        return
    output.research_status(res)


@app.command()
def diagnostics(
    offline: bool = typer.Option(False, "--offline", help="Skip the network checks."),
    json_out: bool = JSON,
) -> None:
    """A report to paste into a support request or GitHub issue. Contains no token and no library contents."""
    ch = doctor_mod.run(offline=offline)
    report = {
        "kx": ch["kx"], "python": ch["python"]["version"], "os": ch["os"], "install": doctor_mod.install_method(),
        "endpoint": ch["endpoint"], "signed_in": ch["auth"]["signed_in_token"], "token_store": ch["auth"]["store"],
        "extras": {k: v["installed"] for k, v in ch["extras"].items()},
        "ollama_running": ch["ollama"]["running"],
        "network": [{k: n.get(k) for k in ("name", "ok", "status", "ms", "error")} for n in ch["network"]],
        "feeds": feeds.status(),
        "update_check": config.get("update_check", "on"),
    }
    if json_out:
        output.emit_json(report)
        return
    lines = ["### kx diagnostics", "", "```"]
    lines += [f"kx {report['kx']}  Python {report['python']}  {report['os']['system']} {report['os']['release']} "
              f"({report['os']['machine']})  installed with {report['install']}",
              f"endpoint {report['endpoint']}  signed in: {report['signed_in']}  token store: {report['token_store']}",
              "extras: " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in report["extras"].items())
              + f"  ollama: {'running' if report['ollama_running'] else 'off'}"]
    for n in report["network"]:
        lines.append(f"net {n['name']:<15} {'ok' if n['ok'] else 'FAIL'} {n.get('status') or n.get('error') or ''}"
                     + (f" {n['ms']} ms" if n.get("ms") is not None else ""))
    for f in report["feeds"]:
        lines.append(f"feed {f['feed']:<8} " + (f"as of {f['as_of']}{' STALE' if f['stale'] else ''}" if f["cached"] else "not saved"))
    lines.append("```")
    print("\n".join(lines))


def _strip(res: dict, drop: tuple = ()) -> dict:
    """The JSON envelope for feed answers (schema, dates, sources, data)."""
    return {k: v for k, v in res.items() if k not in drop}


# ── Library ───────────────────────────────────────────────────────────────

@library_app.command("add")
@handled
def library_add(
    refs: List[str] = typer.Argument(None, metavar="REFS", help="arXiv ids, DOIs, or paths to local PDFs / notes."),
    from_file: Optional[Path] = typer.Option(None, "--from-file", help="Import papers from a JSON file (offline)."),
    pdf: bool = typer.Option(False, "--pdf", help="Download the open PDF too (used by kx rag index)."),
    copy: bool = typer.Option(False, "--copy", help="Copy local files into the library folder."),
    tag: List[str] = typer.Option(None, "--tag", "-t", help="Tag to attach (repeatable)."),
    json_out: bool = JSON,
) -> None:
    """Add papers to your library."""
    refs = refs or []
    tags = tag or []
    if not refs and not from_file:
        output.error("give at least one arXiv id, DOI or file, or --from-file.")
        raise typer.Exit(code=2)
    added: list[dict] = []
    failed: list[dict] = []
    if from_file:
        for p, extras in library.read_import_file(from_file):
            entry, created = library.add(p, tags + extras["tags"], extras["pdf_path"])
            added.append({**entry, "created": created})
            if extras.get("warning"):
                output.warn(extras["warning"])
    with _client() as client:
        for ref in refs:
            path = Path(ref).expanduser()
            try:
                if path.is_file():
                    if path.suffix.lower() == ".pdf":
                        p, dest = library.from_local_pdf(path, copy=copy)
                    else:
                        p, dest = Paper(title=path.stem, source="local file"), path.resolve()
                    entry, created = library.add(p, tags, dest)
                elif arxiv_id(ref) or doi(ref):
                    p = resolve(ref, client)
                    if p is None:
                        raise library.LibraryError(f"could not find '{ref}'.")
                    dest = None
                    if pdf and p.pdf_url:
                        dest = _download(p, library.pdf_dir(), client)
                    elif pdf:
                        output.warn(f"no open PDF for {ref}; added metadata only.")
                    entry, created = library.add(p, tags, dest)
                else:
                    raise library.LibraryError(f"'{ref}' is not an arXiv id, DOI or existing file.")
                added.append({**entry, "created": created})
            except (net.SourceError, library.LibraryError) as exc:
                failed.append({"ref": ref, "error": str(exc)})
                # Listed in the result below; a second JSON object here would break --json.
                output.error(f"{ref}: {exc}", json_object=False)
    if json_out:
        output.emit_json({"ok": not failed, "added": added, "failed": failed, "library": str(library.library_path())})
    else:
        for e in added:
            verb = "added" if e["created"] else "updated"
            output.ok(f"{verb.capitalize()} {output.escape(e['key'])}  {output.escape(e.get('title') or '')}")
    # Any failure fails the command, so a script can trust the exit code; the result above says
    # which references were added and which were not.
    if failed:
        raise typer.Exit(code=1)


@library_app.command("list")
@handled
def library_list(
    tag: Optional[str] = typer.Option(None, "--tag", "-t", help="Only papers with this tag."),
    json_out: bool = JSON,
) -> None:
    """List the papers in your library."""
    items = library.load()
    if tag:
        items = [i for i in items if tag in (i.get("tags") or [])]
    if json_out:
        output.emit_json(items)
    else:
        output.library_table(items)


@library_app.command("search")
@handled
def library_search(
    query: str = typer.Argument(..., metavar="QUERY", help="Words to look for."),
    limit: int = typer.Option(10, "--limit", "-n", min=1, max=100),
    json_out: bool = JSON,
) -> None:
    """Keyword search over your library (offline)."""
    hits = library.search(query, limit)
    if json_out:
        output.emit_json(hits)
    else:
        output.library_table(hits)


@library_app.command("remove")
@handled
def library_remove(ref: str = typer.Argument(..., help="Key, arXiv id, DOI or number from `kx library list`."),
                   json_out: bool = JSON) -> None:
    """Remove a paper from your library (files on disk are left alone)."""
    entry = library.remove(ref)
    if entry is None:
        output.error(f"'{ref}' is not in your library.")
        raise typer.Exit(code=1)
    if json_out:
        output.emit_json({"removed": entry["key"]})
    else:
        output.ok(f"Removed {output.escape(entry['key'])}")


@library_app.command("export")
@handled
def library_export(
    fmt: str = typer.Option("bibtex", "--format", "-f", help="bibtex | apa | json"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write to a file instead of stdout."),
    json_out: bool = JSON,
) -> None:
    """Export your library as BibTeX, APA or JSON."""
    items = library.load()
    if fmt == "json":
        text = json.dumps({"version": library.VERSION, "papers": items}, indent=2, ensure_ascii=False)
    elif fmt == "bibtex":
        text = cite_mod.bibtex_many(items)  # unique keys even for same-author, same-year papers
    elif fmt == "apa":
        text = "\n".join(cite_mod.apa(i) for i in items)
    else:
        output.error("--format must be bibtex, apa or json.")
        raise typer.Exit(code=2)
    if out:
        config.write_text_atomic(Path(out), text + "\n")
    if json_out:
        output.emit_json({"format": fmt, "count": len(items), "path": str(out) if out else None,
                          "content": None if out else text})
    elif out:
        output.ok(f"Wrote {len(items)} entr{'y' if len(items) == 1 else 'ies'} to {output.escape(str(out))}")
    else:
        print(text)


# ── Local RAG ─────────────────────────────────────────────────────────────

@rag_app.command("index")
@handled
def rag_index_cmd(
    path: List[Path] = typer.Option(None, "--path", "-p", help="Extra folder or file of PDFs/notes (remembered)."),
    forget: List[Path] = typer.Option(None, "--forget", help="Stop indexing a remembered path."),
    forget_all: bool = typer.Option(False, "--forget-all-paths", help="Stop indexing every remembered path."),
    embeddings: Optional[bool] = typer.Option(None, "--embeddings/--no-embeddings",
                                              help="Require / skip Ollama embeddings (default: use if running)."),
    json_out: bool = JSON,
) -> None:
    """Build the local index from your library (plus any --path)."""
    def progress(done, total):
        if not json_out:
            output.err.print(f"[dim]embedded {done}/{total} chunks[/dim]")
    summary = rag_index.build([str(p) for p in path or []], embeddings=embeddings, progress=progress,
                              forget=[str(p) for p in forget or []], forget_all=forget_all)
    for w in summary["warnings"]:
        output.warn(w)
    if json_out:
        output.emit_json(summary)
    else:
        mode = f"BM25 + {summary['embeddings']} embeddings" if summary["embeddings"] else "BM25 keyword search"
        output.console.print(f"[green]Indexed[/green] {summary['documents']} documents, "
                             f"{summary['chunks']} chunks ({mode}).")
        output.console.print(f"[dim]Saved to {output.escape(output.tidy_path(summary['index']))}  (this machine only)[/dim]")


@rag_app.command("ask")
@handled
def rag_ask(
    question: str = typer.Argument(..., metavar="QUESTION", help="Your question."),
    k: int = typer.Option(5, "-k", min=1, max=50, help="Passages to retrieve."),
    no_llm: bool = typer.Option(False, "--no-llm", help="Return passages only, even if Ollama is running."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Ollama model (default: config ollama_model)."),
    json_out: bool = JSON,
) -> None:
    """Ask your library. Private: runs on this machine (Ollama for answers if it is running)."""
    res = rag_index.ask(question, k=k, llm=not no_llm, model=model)
    if json_out:
        output.emit_json(res)
    else:
        output.rag_result(res)


@rag_app.command("status")
@handled
def rag_status(json_out: bool = JSON) -> None:
    """Show what is indexed. Exits 1 when the index is damaged or refused."""
    idx, reason = rag_index._read_index()
    if reason:
        msg = rag_index._refused(reason)
        if json_out:
            output.emit_json({"ok": False, "index": None, "error": msg})
        else:
            output.error(msg)
        raise typer.Exit(code=1)
    data = ({"built_at": idx.get("built_at"), "documents": len(idx.get("docs", [])),
             "chunks": len(idx.get("chunks", [])), "embed_model": idx.get("embed_model"),
             "paths": idx.get("paths", []), "index": str(rag_index.index_path())} if idx else None)
    if json_out:
        output.emit_json({"index": data})
    elif not data:
        output.console.print("No index yet. Run: kx rag index")
    else:
        output.console.print(f"{data['documents']} documents, {data['chunks']} chunks, built {data['built_at']}"
                             + (f", embeddings {data['embed_model']}" if data["embed_model"] else ", BM25 only"))
        for p in data["paths"]:
            output.console.print(f"  [dim]{output.escape(output.tidy_path(p))}[/dim]")


# ── MCP ───────────────────────────────────────────────────────────────────

@app.command()
def mcp(
    config_for: Optional[str] = typer.Option(
        None, "--config",
        help="Print a config snippet for: claude-desktop, claude-code, goose, cline, continue, openhands, open-webui, cursor, antigravity."),
    write: bool = typer.Option(False, "--write",
                               help="With --config (JSON clients): add kinetixai to the client's config file. "
                                    "Other servers are kept; the old file is saved as .bak."),
    file: Optional[Path] = typer.Option(None, "--file", help="With --write: the config file to update instead of the default."),
    info: bool = typer.Option(False, "--info", help="List the tools and whether the mcp package is installed."),
    private_rag: bool = typer.Option(
        False, "--private-rag",
        help="Let the rag_ask tool return passages from your own indexed documents to the agent (off by default). "
             "With --config, adds the flag to the generated config."),
    library_search: bool = typer.Option(
        False, "--library-search",
        help="Let the library_search tool return entries of your own library (titles, authors, abstracts, "
             "tags, PDF file names) to the agent (off by default). With --config, adds the flag."),
    notes: bool = typer.Option(
        False, "--notes",
        help="Let the notes_list and notes_search tools read your notes (off by default). With --config, adds the flag."),
    notes_write: bool = typer.Option(
        False, "--notes-write",
        help="Also let the notes_add tool add notes when you ask the agent to (off by default; includes --notes)."),
    json_out: bool = JSON,
) -> None:
    """Run an MCP server on stdio so agents (Goose, Cline, Continue, OpenHands, ...) can use kx.

    Nothing from your machine reaches the agent by default. library_search needs --library-search
    and rag_ask needs --private-rag; each flag turns on only its own tool."""
    from . import mcp_server
    if (write or file) and not config_for:
        output.error("--write and --file need --config CLIENT.")
        raise typer.Exit(code=2)
    if file and not write:
        output.error("--file only applies with --write.")
        raise typer.Exit(code=2)
    if config_for and write:
        if config_for not in mcp_server.CLIENTS:
            output.error(f"unknown client {config_for!r}; choose from: {', '.join(mcp_server.CLIENTS)}")
            raise typer.Exit(code=2)
        try:
            res = mcp_server.write_config(config_for, file, private_rag=private_rag, library_search=library_search,
                                          notes=notes, notes_write=notes_write)
        except ValueError as exc:
            output.error(str(exc))
            raise typer.Exit(code=2)
        except (mcp_server.ConfigWriteError, OSError) as exc:
            output.error(str(exc))
            raise typer.Exit(code=1)
        if json_out:
            output.emit_json(res)
        elif not res["changed"]:
            output.console.print(f"kinetixai is already set up in {output.escape(str(res['file']))}", soft_wrap=True)
        else:
            verb = "created" if res["created"] else "updated"
            output.ok(f"{verb.capitalize()} {output.escape(str(res['file']))}")
            if res["backup"]:
                output.console.print(f"[dim]previous file saved as {output.escape(str(res['backup']))}[/dim]", soft_wrap=True)
            if res.get("dropped_flags"):
                output.warn(f"the previous setup had {', '.join(res['dropped_flags'])}, which this one does not. "
                            "Give every flag you want in one command, for example: "
                            f"kx mcp --config {config_for} {' '.join(res['dropped_flags'] + [a for a in res['entry'].get('args', []) if a.startswith('--')])} --write")
            output.console.print(f"[dim]servers: {', '.join(res['servers'])}. "
                                 f"Restart {mcp_server.CLIENTS[config_for]} to load it.[/dim]", soft_wrap=True)
        return
    if config_for:
        try:
            snip = mcp_server.config_snippet(config_for, private_rag=private_rag, library_search=library_search,
                                             notes=notes, notes_write=notes_write)
        except ValueError as exc:
            output.error(str(exc))
            raise typer.Exit(code=2)
        if json_out:
            output.emit_json(snip)
        else:
            output.err.print(f"# {mcp_server.CLIENTS[config_for]}: {snip['file']}")
            print(snip["snippet"].rstrip())
            if snip.get("note"):
                output.err.print(f"# {snip['note']}")
        return
    if info or json_out:
        data = mcp_server.info(private_rag=private_rag, library_search=library_search, notes=notes, notes_write=notes_write)
        if json_out:
            output.emit_json(data)
        else:
            output.console.print(f"Tools: {', '.join(data['tools'])}")
            output.console.print(f"mcp package installed: {data['mcp_installed']}")
            output.console.print("rag_ask over your own documents: "
                                 + ("on (--private-rag)" if private_rag else "off (start with --private-rag to allow)"))
            output.console.print("library_search over your library: "
                                 + ("on (--library-search)" if library_search
                                    else "off (start with --library-search to allow)"))
            output.console.print("notes_list / notes_search over your notes: "
                                 + ("on" if notes or notes_write else "off (start with --notes to allow)")
                                 + "; notes_add: " + ("on (--notes-write)" if notes_write else "off (start with --notes-write to allow)"))
        return
    try:
        mcp_server.run(private_rag=private_rag, library_search=library_search, notes=notes, notes_write=notes_write)
    except mcp_server.MissingMcp as exc:
        output.error(str(exc))
        raise typer.Exit(code=1)


# ── Config ────────────────────────────────────────────────────────────────

@config_app.command("show")
def config_show(json_out: bool = JSON) -> None:
    """Print the current settings and config file path."""
    cfg = config.load()
    if json_out:
        output.emit_json({"settings": config.display(cfg), "path": str(config.config_path()),
                          "data_dir": str(config.data_dir()), "settings_file_ignored": config.refusal()})
        return
    for k, v in config.display(cfg).items():
        output.console.print(f"{output.escape(k)} = {output.escape(str(v))}")
    output.console.print(f"[dim]{output.escape(output.tidy_path(config.config_path()))}[/dim]")


@config_app.command("get")
def config_get(key: str = typer.Argument(..., metavar="KEY"), json_out: bool = JSON) -> None:
    """Print one setting."""
    cfg = config.load()
    if key not in cfg:
        output.error(f"unknown setting {key!r}. Settings: {', '.join(sorted(config.KEYS))}")
        raise typer.Exit(code=1)
    shown = config.display(cfg)[key]
    if json_out:
        output.emit_json({key: shown})
    else:
        output.console.print(output.escape(str(shown)))


@config_app.command("set")
def config_set(key: str = typer.Argument(..., metavar="KEY"), value: str = typer.Argument(..., metavar="VALUE"),
               json_out: bool = JSON) -> None:
    """Change one setting: endpoint, limit, ollama_url, ollama_model, embed_model, token_store (auto|file),
    allow_remote_ollama (true|false: let agent requests use a non-local Ollama; off by default)."""
    try:
        val = config.validate(key, value)
    except ValueError as exc:
        output.error(str(exc))
        raise typer.Exit(code=2)
    try:
        path = config.set_value(key, val)
    except config.ConfigRefused as exc:
        output.error(f"{exc}. Nothing was changed; fix the file first (it keeps your other settings).")
        raise typer.Exit(code=1)
    shown = config.redact_url(val) if key in config.URL_KEYS else val
    if json_out:
        output.emit_json({key: shown, "path": str(path)})
    else:
        output.ok(f"Set {output.escape(key)} = {output.escape(str(shown))}  [dim]{output.escape(output.tidy_path(path))}[/dim]")


# ── helpers ───────────────────────────────────────────────────────────────

def _resolve(ident: str, client: httpx.Client) -> Paper | None:
    return resolve(ident, client)


def _download(paper: Paper, out: Path, client: httpx.Client) -> Path:
    out = Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    raw = paper.arxiv_id or paper.doi or "paper"
    name = re.sub(r"[^A-Za-z0-9._-]", "_", raw)  # safe on every filesystem, Windows included
    dest = out / f"{name}.pdf"
    tmp = dest.with_suffix(".part")
    try:
        tmp.unlink()  # a stale file or a planted link is removed, never written through
    except FileNotFoundError:
        pass
    try:
        with client.stream("GET", paper.pdf_url) as resp:
            if resp.status_code >= 400:
                raise net.SourceError("PDF", f"download failed (HTTP {resp.status_code}).")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
            with os.fdopen(fd, "wb") as fh:
                for chunk in resp.iter_bytes():  # size-capped by the client's transport (decoded bytes)
                    fh.write(chunk)
        os.replace(tmp, dest)
    except net.ResponseTooLarge as exc:
        raise net.SourceError("PDF", f"download stopped: the file is {exc}.")
    except httpx.HTTPError as exc:
        raise net.SourceError("PDF", f"download failed ({exc.__class__.__name__}).")
    finally:
        try:
            tmp.unlink()  # nothing half-written is left behind
        except FileNotFoundError:
            pass
    return dest


_NUMBER = re.compile(r"-\d+(\.\d+)?")


def _bare(p) -> str:
    try:
        return str(p.bare_type())
    except Exception:  # noqa: BLE001
        return ""


def _meta(p) -> str:
    """What to type after an option, in an example: FILE for paths, else the option's own name."""
    name = str(p.metavar or p.name or "value").strip("<>[]_").lower()
    return "FILE" if name in ("out", "file", "path", "from_file") else name.upper()


def _option_swallows_option(args: list[str]) -> tuple[str, str] | None:
    """An option that needs a value followed by another option (kx notes export -o -f notes.json) would
    take that option as its value, and the real value would be read as something else. Caught here, for
    every command, with a message that says what to type instead."""
    if "--" in args:
        args = args[: args.index("--")]  # everything after -- is text
    cmd = typer.main.get_command(app)  # typer ships its own click: checked by shape, not by class
    path = ["kx"]
    i = 0
    value_opts: dict = {}
    known: set[str] = {"--help"}  # every option name the command has: a value like "-free" still passes

    def is_group(c):
        return hasattr(c, "get_command") and hasattr(c, "list_commands")

    def collect(c):
        for p in c.params:
            if getattr(p, "param_type_name", "") != "option":
                continue
            known.update((*p.opts, *p.secondary_opts))
            if not p.is_flag and not getattr(p, "count", False):
                for name in (*p.opts, *p.secondary_opts):
                    value_opts[name] = p

    collect(cmd)
    while is_group(cmd) and i < len(args):
        a = args[i]
        if a.startswith("-"):
            i += 1
            continue
        sub = cmd.get_command(cmd.context_class(cmd), a)
        if sub is None:
            return None  # an unknown command: the parser says so
        cmd, path = sub, path + [a]
        collect(cmd)
        i += 1
    for j in range(i, len(args) - 1):
        tok, nxt = args[j], args[j + 1]
        if "=" in tok or tok not in value_opts:
            continue
        if nxt.split("=", 1)[0] in known and not _NUMBER.fullmatch(nxt):
            p = value_opts[tok]
            meta = _meta(p)
            example = " ".join(path + [tok, meta])
            if path[1:] == ["notes", "export"]:
                example = "kx notes export -f json -o notes.json"
            return (f"{tok} needs a value, but the next word is the option {nxt}.",
                    f"put the value straight after {tok}, for example: {example}"
                    + (f" (if the value really is {nxt}, write {tok}={nxt})"
                       if tok.startswith("--") and _bare(p) == "str" else ""))
    for j in range(i, len(args)):
        tok = args[j]
        after_value_opt = j > 0 and args[j - 1] in value_opts
        if tok.startswith("-") and " " in tok and tok not in known and not after_value_opt:
            # Words that start with a dash ("-based methods work") are read as an unknown option.
            return (f"{tok[:40]!r} starts with a dash, so it is read as an option, not as text.",
                    f"put -- before the text, for example: {' '.join(path)} ... -- \"{tok[:40]}\"")
    if len(args) > i and args[-1] in value_opts:
        tok = args[-1]
        p = value_opts[tok]
        meta = _meta(p)
        return (f"{tok} needs a value.", f"for example: {' '.join(path + [tok, meta])}")
    return None


def main() -> None:
    """Console entry point. Keeps output from crashing on non-UTF-8 consoles,
    and shows a once-a-day upgrade notice on stderr after a successful run."""
    if sys.argv[1:] == [reader.WORKER_FLAG]:
        # The standalone binary's PDF reader process (see reader._extract): PDF on stdin, JSON on stdout.
        reader._worker_main()
        return
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    args = sys.argv[1:]
    if "--" in args:
        args = args[: args.index("--")]
    output.JSON_ERRORS = "--json" in args
    long = next((i for i, a in enumerate(args) if len(a) > MAX_ARG_CHARS), None)
    if long is not None:
        # Refused before any work, and not echoed back.
        output.error(f"argument {long + 1} is longer than {MAX_ARG_CHARS} characters.")
        raise SystemExit(exitcodes.USAGE)
    try:
        mixed = _option_swallows_option(args)
    except Exception:  # noqa: BLE001 - a usability check must never stop a command from running
        mixed = None
    if mixed:
        output.error(mixed[0], hint=mixed[1])
        raise SystemExit(exitcodes.USAGE)
    try:
        app()
    except SystemExit as exc:
        if exc.code in (0, None) and (args[:1] or [""])[0] != "mcp" and "--offline" not in args:
            updates.maybe_print()
        raise


if __name__ == "__main__":
    main()
