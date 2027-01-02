"""Rendering: human tables (rich) or machine JSON.

JSON is written as ASCII (non-ASCII escaped), so piping works on any
console code page, including legacy Windows ones.
"""
from __future__ import annotations

import functools
import json
import re
import sys

from rich.console import Console
from rich.markup import escape as _rich_escape

# Control characters (escape sequences, bells, carriage returns, C1 codes) in text from feeds, papers,
# repos or the site would let that text move the cursor, recolour or rewrite what the terminal shows.
# Every value kx prints goes through escape(), which drops them (newlines and tabs stay).
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def clean(text) -> str:
    return _CONTROLS.sub("", str(text))


def escape(text) -> str:
    return _rich_escape(clean(text))
from rich import box
from rich.panel import Panel
from rich.table import Table as _RichTable

from .models import Paper, Researcher

def Table(*args, **kw) -> _RichTable:  # noqa: N802 - a drop-in for rich's Table with kx's house style
    """Every kx table: rounded grey frame, cyan bold headers, left-aligned bold title."""
    kw["box"] = box.ROUNDED
    kw.setdefault("header_style", "bold cyan")
    kw.setdefault("border_style", "bright_black")
    kw.setdefault("title_style", "bold")
    kw.setdefault("title_justify", "left")
    kw.setdefault("pad_edge", True)
    return _RichTable(*args, **kw)


def heading(text: str, sub: str = "") -> None:
    """A section heading: bold title and an optional dim line under it (both markup-safe already)."""
    console.print(f"[bold]{text}[/bold]" + (f"\n[dim]{sub}[/dim]" if sub else ""), soft_wrap=True)


console = Console()
err = Console(stderr=True)


def _no_userinfo(obj):
    """Backstop for every --json output: user:password (or a token in the user
    name) inside any URL-like string is replaced by ***."""
    from .config import mask
    if isinstance(obj, str):
        return mask(obj) if "@" in obj else obj  # only URL-shaped tokens with user info change
    if isinstance(obj, dict):
        return {k: _no_userinfo(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_no_userinfo(v) for v in obj]
    return obj


def emit_json(data) -> None:
    data = _no_userinfo(json.loads(json.dumps(data, default=str)))
    sys.stdout.write(json.dumps(data, indent=2, ensure_ascii=True, default=str) + "\n")
    sys.stdout.flush()


def _hint(hint: str | None) -> None:
    if hint:
        err.print(f"  [cyan]hint:[/cyan] {escape(str(hint))}", soft_wrap=True)


def warn(msg: str, *, hint: str | None = None) -> None:
    err.print(f"[bold yellow]warning:[/bold yellow] {escape(str(msg))}", soft_wrap=True)
    _hint(hint)


def ok(msg: str) -> None:
    """A finished action: one green check line on stdout (msg is already markup-safe)."""
    console.print(f"[green]✓[/green] {msg}", soft_wrap=True)


# Set by cli.main() when the command line asks for --json, so that errors are
# machine-readable too: one {"ok": false, "error": ...} object on stdout, in
# addition to the human message on stderr. Exit codes are unchanged.
JSON_ERRORS = False
_json_error_emitted = False


def error(msg: str, *, json_object: bool = True, hint: str | None = None) -> None:
    """Report an error on stderr, and in --json mode as one object on stdout.

    A command that reports per-item failures inside its own JSON result passes json_object=False,
    so stdout stays a single document: the command's result, which lists what failed.
    """
    global _json_error_emitted
    err.print(f"[bold red]error:[/bold red] {escape(str(msg))}", soft_wrap=True)
    _hint(hint)
    if json_object and JSON_ERRORS and not _json_error_emitted:
        _json_error_emitted = True
        emit_json({"ok": False, "error": str(msg), **({"hint": str(hint)} if hint else {})})


def _short_authors(authors: list[str], n: int = 3) -> str:
    if not authors:
        return ""
    head = ", ".join(authors[:n])
    return head + (f" +{len(authors) - n}" if len(authors) > n else "")


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 3].rstrip() + "..."


def _num(n) -> str:
    if n is None:
        return ""
    n = int(n)
    for div, suf in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "k")):
        if n >= div:
            return f"{n / div:.1f}{suf}".replace(".0", "")
    return str(n)


def papers(items: list[Paper], as_json: bool) -> None:
    if as_json:
        emit_json([p.to_dict() for p in items])
        return
    if not items:
        console.print("[dim]No results.[/dim]")
        return
    table = Table(show_lines=False, expand=True)
    table.add_column("#", style="dim", width=3)
    table.add_column("Title", ratio=5, no_wrap=False)
    table.add_column("Authors", ratio=3, no_wrap=False)
    table.add_column("Year", width=5)
    table.add_column("Cites", justify="right", width=6)
    table.add_column("Source", width=16)
    for i, p in enumerate(items, 1):
        table.add_row(
            str(i),
            escape(p.title or ""),
            escape(_short_authors(p.authors)),
            str(p.year or ""),
            str(p.citations if p.citations is not None else ""),
            escape(p.source),
        )
    console.print(table)


def paper_detail(p: dict) -> None:
    console.print(f"[bold]{escape(p.get('title') or '')}[/bold]")
    meta = [x for x in [_short_authors(p.get("authors") or [], 6), str(p.get("year") or ""), p.get("venue") or ""] if x]
    if meta:
        console.print(escape("  ·  ".join(meta)))
    for label, key in (("arXiv", "arxiv_id"), ("DOI", "doi"), ("URL", "url"), ("PDF", "pdf_url")):
        if p.get(key):
            console.print(f"[dim]{label}:[/dim] {escape(str(p[key]))}")
    if p.get("citations") is not None:
        console.print(f"[dim]Citations:[/dim] {p['citations']}")
    if p.get("abstract"):
        console.print()
        console.print(escape(p["abstract"]))


def researchers(items: list[Researcher], as_json: bool) -> None:
    if as_json:
        emit_json([r.to_dict() for r in items])
        return
    if not items:
        console.print("[dim]No researchers found.[/dim]")
        return
    for r in items:
        console.print(f"[bold]{escape(r.name)}[/bold]" + (f"  [dim]ORCID {r.orcid}[/dim]" if r.orcid else ""))
        if r.affiliation:
            console.print(f"  {escape(r.affiliation)}")
        stats = [f"{label} {_num(v)}" for label, v in (("works", r.works_count), ("citations", r.cited_by_count),
                                                         ("h-index", r.h_index)) if v is not None]
        if stats:
            console.print("  [dim]" + "  ·  ".join(stats) + "[/dim]")
        if r.topics:
            console.print("  [dim]Topics:[/dim] " + escape(", ".join(r.topics)))
        if r.url:
            console.print(f"  [blue]{escape(r.url)}[/blue]" + (f"   [dim]kx authors works {r.openalex_id}[/dim]" if r.openalex_id else ""))
        for w in r.works[:5]:
            console.print(f"    - {escape(w)}")
        console.print()


def answer(data: dict, as_json: bool) -> None:
    if as_json:
        emit_json(data)
        return
    console.print(escape(data.get("answer", "").strip()))
    cites = data.get("citations") or []
    if cites:
        console.print()
        console.print("[dim]Sources[/dim]")
        for c in cites:
            console.print(f"  \\[{c.get('n', '')}] {escape(str(c.get('source', '')))}")


def repos(data: dict) -> None:
    info = data.get("paper")
    if info and info.get("title"):
        console.print(f"[bold]{escape(info['title'])}[/bold]  [dim]{info.get('hf_url', '')}[/dim]")
    items = data.get("repos") or []
    if not items:
        console.print("[dim]No implementations found.[/dim]")
        return
    table = Table(expand=True)
    table.add_column("#", style="dim", width=3)
    table.add_column("Repository", ratio=4, min_width=18, overflow="fold")
    table.add_column("Stars", justify="right", width=7)
    table.add_column("Lang", width=10, overflow="ellipsis", no_wrap=True)
    table.add_column("License", width=12, overflow="ellipsis", no_wrap=True)
    table.add_column("About", ratio=3)
    for i, r in enumerate(items, 1):
        name = escape(r["name"]) + (" [green](official)[/green]" if r.get("official") else "")
        table.add_row(str(i), name, _num(r.get("stars")), escape(r.get("language") or ""),
                      escape(r.get("license") or ""), escape(_clip(r.get("description") or "", 90)))
    console.print(table)
    console.print("[dim]Open: https://github.com/<repository>[/dim]")


def hub(items: list[dict], kind: str) -> None:
    if not items:
        console.print(f"[dim]No {kind} found.[/dim]")
        return
    table = Table(expand=True)
    table.add_column("#", style="dim", width=3)
    table.add_column("Model" if kind == "models" else "Dataset", ratio=4)
    table.add_column("Downloads", justify="right", width=10)
    table.add_column("Likes", justify="right", width=7)
    table.add_column("License", width=14)
    table.add_column("Task", ratio=2)
    for i, m in enumerate(items, 1):
        table.add_row(str(i), escape(m["id"]), _num(m.get("downloads")), _num(m.get("likes")),
                      escape(m.get("license") or ""), escape(m.get("task") or ""))
    console.print(table)


def library_table(items: list[dict]) -> None:
    if not items:
        console.print("[dim]Your library is empty. Add one with: kx library add 1706.03762[/dim]")
        return
    table = Table(expand=True)
    table.add_column("#", style="dim", width=3)
    table.add_column("Key", ratio=2, min_width=16, overflow="fold")
    table.add_column("Title", ratio=5)
    table.add_column("Year", width=5)
    table.add_column("PDF", width=4)
    table.add_column("Tags", ratio=1, min_width=8, overflow="fold")
    for i, e in enumerate(items, 1):
        table.add_row(str(i), escape(e["key"]), escape(e.get("title") or ""), str(e.get("year") or ""),
                      "yes" if e.get("pdf_path") else "", escape(", ".join(e.get("tags") or [])))
    console.print(table)


def rag_result(res: dict) -> None:
    if res.get("answer"):
        where = "on this machine" if res.get("local") else "sent to Ollama"
        _answer_panel(res["answer"], where, res.get("model"))
        t = Table(title="Sources", expand=True)
        t.add_column("#", style="bold", width=4, no_wrap=True)
        t.add_column("Paper", ratio=3)
        t.add_column("Page", width=5)
        t.add_column("Key", style="dim", ratio=1, overflow="fold")
        for p in res["passages"]:
            t.add_row(f"\\[{p['n']}]", escape(p["title"]), str(p.get("page") or ""), escape(p["key"]))
        console.print(t)
        console.print(f"[dim]Answered by {escape(res.get('model') or '')} via Ollama "
                      f"({res['retrieval']} retrieval).[/dim]")
    else:
        if res.get("note"):
            console.print(f"[bold yellow]![/bold yellow] [yellow]{escape(res['note'])}[/yellow]", soft_wrap=True)
        rows = []
        for p in res["passages"]:
            page = f", p. {p['page']}" if p.get("page") else ""
            text = p["text"]
            rows.append((f"\\[{p['n']}]", escape(p["title"] + page) + f"\n[dim]{escape(p['key'])}[/dim]",
                         escape(text[:600] + ("..." if len(text) > 600 else ""))))
        t = Table(title="Passages", expand=True, show_lines=True)
        t.add_column("#", style="bold", width=4, no_wrap=True)
        t.add_column("Paper", ratio=1)
        t.add_column("Passage", ratio=3)
        for r in rows:
            t.add_row(*r)
        console.print(t)
    if res.get("local"):
        console.print("[green]●[/green] [dim]Private: retrieval and answer ran on this machine; nothing was sent anywhere.[/dim]")
    else:
        console.print(f"[yellow]Note:[/yellow] text was sent to the Ollama server at {escape(res['ollama_url'])}.")


def doctor(ch: dict) -> None:
    print_ = functools.partial(console.print, soft_wrap=True)

    def mark(ok):
        return "[green]ok[/green]" if ok else "[red]no[/red]"

    print_(f"[bold]kx {ch['kx']}[/bold]")
    py = ch["python"]
    print_(f"  Python      {py['version']}  {mark(py['ok'])}  [dim]{escape(tidy_path(py['executable']))}[/dim]")
    o = ch["os"]
    print_(f"  OS          {o['system']} {o['release']} ({o['machine']})")
    for k, v in ch["paths"].items():
        print_(f"  {k:<11} [dim]{escape(tidy_path(v))}[/dim]")
    print_(f"  Endpoint    {escape(ch['endpoint'])}")
    a = ch["auth"]
    print_(f"  Token       {mark(a['signed_in_token'])} {('(' + a['token_source'] + ')') if a['token_source'] else ''}"
                  f"  [dim]store: {a['store']}[/dim]")
    lib = ch["library"]
    idx = lib.get("rag_index")
    print_(f"  Library     {lib.get('papers')} papers; RAG index: "
                  + (f"{idx['chunks']} chunks" + (f", embeddings {idx['embed_model']}" if idx.get("embed_model") else "")
                     if idx else "not built"))
    for name, e in ch["extras"].items():
        label = f"\\[{name}] extra"
        print_(f"  {label:<17} {mark(e['installed'])}  [dim]{e['for']}[/dim]")
    ol = ch["ollama"]
    print_(f"  Ollama      {mark(ol['running'])}  [dim]{escape(ol['url'])}[/dim]"
                  + (f"  models: {escape(', '.join(ol['models'][:6]))}" if ol["models"] else ""))
    for n in ch["network"]:
        detail = f"{n.get('status')} in {n['ms']} ms" if n.get("ms") is not None else n.get("error", "")
        print_(f"  {n['name']:<17} {mark(n['ok'])}  [dim]{detail}[/dim]")
    if ch["advice"]:
        print_()
        print_("[bold]Suggestions[/bold]")
        for line in ch["advice"]:
            print_(f"  - {escape(line)}")


# ── Dated, sourced answers (feeds and live lookups) ───────────────────────

def _when(iso: str | None) -> str:
    if not iso:
        return "date not stated"
    return iso.replace("T", " ")[:16] + (" UTC" if "T" in iso else "")


def tidy_path(p) -> str:
    """A path for people to read, with the home folder shown as ~ (it holds the user name, and
    doctor or config output is often pasted into bug reports). --json keeps the exact path."""
    from pathlib import Path
    s = str(p)
    try:
        home = str(Path.home())
    except (RuntimeError, OSError):
        return s
    if home and home != "/" and (s == home or s.startswith(home.rstrip("/\\") + ("\\" if "\\" in home else "/"))):
        return "~" + s[len(home):]
    return s


def _source_names(sources) -> list[str]:
    """Source names from a feed, whether it lists them as objects or as plain strings."""
    out = []
    for s in sources if isinstance(sources, list) else []:
        name = s.get("name") if isinstance(s, dict) else s if isinstance(s, str) else None
        if name:
            out.append(clean(name))
    return out


def asof(res: dict) -> None:
    """One line on stderr: how old the data is and where it came from."""
    f = res.get("freshness") or {}
    names = ", ".join(_source_names(res.get("sources")))
    age = f.get("age_hours")
    when = f.get("as_of") or res.get("as_of")
    if res.get("refresh_hours") is None:  # a catalogue: show when it was last updated
        line = f"catalogue updated {str(when or 'n/a')[:10]}"
    else:
        age_txt = "" if age is None else (f", {age:.0f} h old" if age >= 1 else ", under an hour old")
        line = f"as of {_when(when)}{age_txt}"
        st = (res.get("refresh") or {}).get("status")
        if st:
            from .feeds import STATUS_LABELS
            line += f"  ·  {STATUS_LABELS.get(st, st)}"
    if names:
        line += f"  ·  source: {names}"
    if res.get("page"):
        line += f"  ·  {res['page']}"
    err.print(f"[dim]{escape(line)}[/dim]", soft_wrap=True)
    st = (res.get("refresh") or {}).get("status")
    if st in ("update_delayed", "source_temporarily_unavailable"):
        from .feeds import STATUS_LABELS
        warn(f"kinetixai.ai reports: {STATUS_LABELS[st]}. This is the last verified update; "
             "kx status shows the details.")
    elif f.get("stale") and age is not None:
        warn(f"this data is older than usual ({age:.0f} h). The site refreshes it every "
             f"{res.get('refresh_hours')} h; try again later or run with --refresh.")
    if res.get("note"):
        warn(res["note"])
    elif res.get("offline"):
        err.print("[dim]offline: showing the copy saved on this machine.[/dim]")


def radar(res: dict) -> None:
    rows = res["data"]
    if not rows:
        console.print("[dim]No trending papers match.[/dim]")
        return
    table = Table(expand=True)
    table.add_column("#", style="dim", width=3)
    table.add_column("Paper", ratio=6)
    table.add_column("Area", ratio=2, min_width=13)
    table.add_column("Votes", justify="right", width=6)
    table.add_column("Published", width=10)
    table.add_column("arXiv", width=11, no_wrap=True)
    for i, p in enumerate(rows, 1):
        table.add_row(str(i), escape(p.get("title") or ""), escape(p.get("area_label") or p.get("area") or ""),
                      _num(p.get("upvotes")), escape(p.get("published") or ""), escape(p.get("arxiv_id") or ""))
    console.print(table)
    console.print("[dim]Explain one: kx explain <arXiv id>   ·   code: kx code <arXiv id>[/dim]")


def areas(res: dict) -> None:
    table = Table(expand=True)
    table.add_column("Area id", ratio=2, no_wrap=True)
    table.add_column("Label", ratio=2)
    table.add_column("Papers", justify="right", width=7)
    table.add_column("Covers", ratio=5)
    for a in res["data"]:
        table.add_row(escape(a["id"]), escape(a["label"]), str(a.get("count", "")), escape(a.get("desc") or ""))
    console.print(table)
    console.print("[dim]Filter: kx radar --area <area id>[/dim]")


def deadline_text(n: dict) -> str:
    """A deadline in its own time zone, then in UTC: "2027-01-04 23:59 AoE (2027-01-05 11:59 UTC)".
    submission_at is the exact moment in UTC; timezone names the zone the venue states it in."""
    from datetime import datetime, timedelta, timezone as dt_tz
    at, tz = n.get("submission_at"), (n.get("timezone") or "").strip()
    try:
        moment = datetime.fromisoformat(str(at).replace("Z", "+00:00"))
        if moment.tzinfo is None:
            raise ValueError
    except (TypeError, ValueError):
        day = str(n.get("submission") or "")[:10]
        return f"{day} {tz}".strip()
    utc = moment.astimezone(dt_tz.utc)
    utc_s = utc.strftime("%Y-%m-%d %H:%M UTC")
    if not tz or tz.upper() == "UTC":
        return utc_s
    if tz.upper() in ("AOE", "ANYWHERE ON EARTH", "UTC-12", "UTC-12:00"):
        local = (utc - timedelta(hours=12)).strftime("%Y-%m-%d %H:%M") + " AoE"
    else:
        try:
            from zoneinfo import ZoneInfo
            local = utc.astimezone(ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M ") + tz
        except Exception:  # noqa: BLE001 - an unknown zone name: UTC alone is still exact
            return utc_s
    return f"{local} ({utc_s})"


def _due(v: dict) -> str:
    n = v.get("next") or {}
    if v.get("status") == "no date yet":
        months = v.get("submission_months") or []
        return "no date yet" + (f" (usually month {', '.join(map(str, months))})" if months else "")
    when = deadline_text(n)
    left = v.get("days_left")
    tail = f"in {left} d" if v.get("status") == "open" else "passed"
    if v.get("status") == "open" and left == 0:
        tail = "today"
    return f"{when}  ({tail})"


def venues(res: dict) -> None:
    rows = res["data"]
    if not rows:
        console.print("[dim]No venues match.[/dim]")
        return
    table = Table()
    table.add_column("Venue", no_wrap=True)
    table.add_column("Rank", width=5)
    table.add_column("Next deadline")
    table.add_column("Event")
    table.add_column("Accept", justify="right", width=7)
    for v in rows:
        n = v.get("next") or {}
        event = " · ".join(x for x in (n.get("title"), n.get("location")) if x)
        acc = v.get("typical_acceptance")
        table.add_row(escape(v.get("acronym") or v.get("id") or ""), escape(v.get("rank") or ""), escape(_due(v)),
                      escape(event), f"{acc:.0%}" if isinstance(acc, (int, float)) else "")
    console.print(table)
    console.print("[dim]Details and the call for papers: kx venues show <acronym>[/dim]")


def venue_detail(v: dict) -> None:
    n = v.get("next") or {}
    console.print(f"[bold]{escape(v.get('acronym') or '')}[/bold]  {escape(v.get('name') or '')}"
                  + (f"  [dim]rank {escape(v['rank'])}[/dim]" if v.get("rank") else ""))
    console.print(f"[dim]Next deadline:[/dim] {escape(_due(v))}")
    if n.get("abstract_deadline"):
        console.print(f"[dim]Abstract deadline:[/dim] {escape(str(n['abstract_deadline']))}")
    if n.get("start"):
        console.print(f"[dim]Conference:[/dim] {escape(n.get('start') or '')} to {escape(n.get('end') or '')}"
                      + (f", {escape(n['location'])}" if n.get("location") else ""))
    for label, key in (("Call for papers", "cfp_url"), ("Deadline source", "source_url")):
        if n.get(key):
            console.print(f"[dim]{label}:[/dim] {escape(n[key])}" + (f"  ({escape(n['source'])})" if key == "source_url" and n.get("source") else ""))
    if v.get("url"):
        console.print(f"[dim]Website:[/dim] {escape(v['url'])}")
    if v.get("tags"):
        console.print(f"[dim]Topics:[/dim] {escape(', '.join(v['tags']))}")
    if isinstance(v.get("typical_acceptance"), (int, float)):
        console.print(f"[dim]Typical acceptance:[/dim] {v['typical_acceptance']:.0%}")
    if v.get("note"):
        console.print(escape(v["note"]))


def catalogue(kind: str, res: dict) -> None:
    rows = res["data"]
    if not rows:
        console.print(f"[dim]No {'Primers' if kind == 'primers' else 'Atlases'} match.[/dim]")
        return
    table = Table(expand=True)
    table.add_column("Slug", no_wrap=True)
    table.add_column("Title", ratio=5)
    table.add_column("Category" if kind == "primers" else "Track", ratio=2, min_width=12)
    table.add_column("Level", width=9)
    table.add_column("Pages", justify="right", width=5)
    table.add_column("Price", no_wrap=True)
    for i in rows:
        table.add_row(escape(i["slug"]), escape(i["title"]), escape(i.get("category") or i.get("track_label") or ""),
                      escape(i.get("level") or ""), str(i.get("pages") or ""), escape(i.get("price") or ""))
    console.print(table)
    console.print(f"[dim]The first 2 pages of each are free to read on the site: kx {kind} show <slug> --open[/dim]")


def catalogue_detail(kind: str, i: dict) -> None:
    console.print(f"[bold]{escape(i['title'])}[/bold]")
    if i.get("subtitle"):
        console.print(escape(i["subtitle"]))
    meta = [x for x in (i.get("level"), i.get("category") or i.get("track_label"),
                        f"{i.get('pages')} pages, first {i.get('free_pages')} free" if i.get("pages") else None,
                        i.get("price")) if x]
    console.print("[dim]" + escape("  ·  ".join(meta)) + "[/dim]")
    if i.get("blurb"):
        console.print()
        console.print(escape(i["blurb"]))
    if i.get("tags"):
        console.print(f"[dim]Tags:[/dim] {escape(', '.join(i['tags']))}")
    console.print(f"[dim]Read:[/dim] {escape(i['url'])}")
    if i.get("buy_url"):
        console.print(f"[dim]Unlock:[/dim] {escape(i['buy_url'])}")


def explain(d: dict) -> None:
    b = d.get("brief") or {}
    console.print(f"[bold]{escape(d.get('title') or '')}[/bold]")
    console.print(f"[dim]{escape(_short_authors(d.get('authors') if isinstance(d.get('authors'), list) else [], 4) or str(d.get('authors') or ''))}"
                  f"  ·  {escape(str(d.get('published') or '')[:10])}  ·  {escape(d.get('arxivUrl') or '')}[/dim]")
    if b.get("one_line"):
        console.print()
        console.print(f"[bold]In one line[/bold]  {escape(b['one_line'])}")
    for label, key in (("Simply put", "eli5"), ("The problem", "problem"), ("Results", "results")):
        if b.get(key):
            console.print()
            console.print(f"[bold]{label}[/bold]")
            console.print(escape(b[key]))
    for label, key in (("How it works", "method"), ("Limitations", "limitations"),
                       ("Open questions", "open_questions"), ("Things to try", "build_ideas")):
        if b.get(key):
            console.print()
            console.print(f"[bold]{label}[/bold]")
            for x in b[key]:
                console.print(f"  - {escape(x)}")
    lenses = b.get("lenses") or {}
    if lenses:
        console.print()
        console.print("[bold]For each reader[/bold]")
        for k in ("student", "engineer", "researcher", "teacher", "leader"):
            if lenses.get(k):
                console.print(f"  [bold]{k.title()}[/bold]: {escape(lenses[k])}")
    gen = d.get("generatedAt") or ""
    err.print(f"[dim]{escape('Written from the paper abstract on arXiv' + (', ' + _when(gen) if gen else '') + '. ' + ('Stored brief.' if d.get('cached') else 'New brief.'))}[/dim]",
              soft_wrap=True)


def works(res: dict) -> None:
    r = res.get("researcher") or {}
    if r.get("name"):
        console.print(f"[bold]{escape(r['name'])}[/bold]" + (f"  [dim]ORCID {r['orcid']}[/dim]" if r.get("orcid") else ""))
    papers([Paper.from_dict(w) for w in res.get("works") or []], False)


def lab_list(data: dict) -> None:
    rows = data.get("papers") or []
    acc = data.get("access") or {}
    q = data.get("quota") or {}
    if not rows:
        console.print("[dim]Your Paper Lab workspace is empty. Add one: kx lab add <arXiv link or id>[/dim]")
    else:
        table = Table(expand=True)
        table.add_column("#", style="dim", width=3)
        table.add_column("Key", ratio=3, overflow="fold")
        table.add_column("Title", ratio=5)
        table.add_column("Added", width=10)
        for i, p in enumerate(rows, 1):
            added = p.get("addedAt")
            day = ""
            if isinstance(added, (int, float)):
                from datetime import datetime, timezone
                day = datetime.fromtimestamp(added / 1000, timezone.utc).strftime("%Y-%m-%d")
            table.add_row(str(i), escape(p.get("key") or ""), escape(p.get("title") or ""), day)
        console.print(table)
    plan = acc.get("label") or acc.get("plan")
    if plan or q:
        used = q.get("used") if isinstance(q, dict) else None
        cap = q.get("limit") if isinstance(q, dict) else None
        tail = f"  ·  new papers this period: {used}/{cap}" if used is not None and cap is not None else ""
        err.print(f"[dim]Plan: {escape(str(plan or ''))}{escape(tail)}[/dim]")


def lab_detail(d: dict, endpoint: str) -> None:
    lab = d.get("lab") or {}
    console.print(f"[bold]{escape(lab.get('title') or (d.get('meta') or {}).get('title') or '')}[/bold]")
    if lab.get("tagline"):
        console.print(escape(lab["tagline"]))
    if lab.get("overview"):
        console.print()
        console.print(escape(lab["overview"]))
    stages = lab.get("viz") or []
    if stages:
        console.print()
        console.print("[bold]Stages: story and math[/bold]")
        for i, st in enumerate(stages, 1):
            console.print(f"  {i}. [bold]{escape(st.get('stage') or '')}[/bold]  {escape(st.get('story') or '')}")
            if st.get("math"):
                console.print(f"     [dim]math:[/dim] {escape(st['math'])}")
    if lab.get("gaps"):
        console.print()
        console.print("[bold]Gaps[/bold]")
        for g in lab["gaps"]:
            console.print(f"  - {escape(g)}")
    nxt = lab.get("next_paper") or {}
    if nxt.get("title"):
        console.print()
        console.print(f"[bold]A next paper to write[/bold]  {escape(nxt['title'])}")
    key = d.get("key") or ""
    err.print(f"[dim]Full 3D lab: {escape(endpoint)}/workspace/paper/?key={escape(key)}  ·  grounded on the abstract"
              + (f", built {escape(_when(d.get('generatedAt')))}" if d.get("generatedAt") else "") + "[/dim]", soft_wrap=True)


def research_status(res: dict) -> None:
    for r in res["feeds"]:
        style = "green" if r.get("status") == "up_to_date" else "yellow"
        label = r["label"] + (" (refreshing now)" if r.get("refreshing") else "")
        console.print(f"[bold]{escape(r['name'])}[/bold]  [{style}]{escape(label)}[/{style}]")
        console.print(f"  data from     {(_when(r['data_fetched_at']) if r.get('data_fetched_at') else 'none yet')}")
        console.print(f"  last success  {(_when(r['last_success_at']) if r.get('last_success_at') else 'none yet')}")
        console.print(f"  next check    {(_when(r['next_check_after']) if r.get('next_check_after') else 'none yet')}")
        names = ", ".join(_source_names(r.get("sources")))
        if names:
            console.print(f"  sources       {escape(names)}", soft_wrap=True)
    every = next((r.get("every_hours") for r in res["feeds"] if r.get("every_hours")), None)
    line = "reported by kinetixai.ai" + (f"  ·  checked for updates every {every:g} h" if every else "")
    err.print(f"[dim]{escape(line)}[/dim]", soft_wrap=True)
    if res.get("offline"):
        warn("kinetixai.ai could not be reached; this is the status saved on this machine.")


# ── Reader, notes and compare ─────────────────────────────────────────────

def reader_card(doc, notes_count: int = 0) -> None:
    s = doc.summary()
    console.print(f"[bold]{escape(s['title'] or s['key'])}[/bold]")
    meta = [f"{s['pages']} pages", f"{s['words']:,} words", f"{s['sections']} sections",
            f"{s['figures']} figures", f"{s['tables']} tables", f"{s['references']} references"]
    if notes_count:
        meta.append(f"{notes_count} of your notes")
    console.print("[dim]" + escape("  ·  ".join(meta)) + "[/dim]")
    if s.get("arxiv_url"):
        console.print(f"[blue]{escape(s['arxiv_url'])}[/blue]")
    if doc.outline:
        console.print()
        outline(doc.outline[:40])
        if len(doc.outline) > 40:
            console.print(f"[dim]  … {len(doc.outline) - 40} more: kx read {escape(doc.arxiv_id or 'FILE.pdf')} --outline[/dim]")
    console.print()
    ref = escape(doc.arxiv_id or "FILE.pdf")  # a local file is named by its path again, not its key
    note_ref = escape(doc.arxiv_id or doc.key)
    console.print(f"[dim]Next: kx read {ref} --section 3  ·  --find WORDS  ·  --ask \"QUESTION\"  ·  "
                  f"--figures  ·  --refs  ·  kx notes add {note_ref} \"...\"[/dim]", soft_wrap=True)


def outline(items: list[dict]) -> None:
    for o in items:
        indent = "  " * (max(1, int(o.get("level") or 1)) - 1)
        num = f"{o['num']} " if o.get("num") else ""
        console.print(f"  {indent}{escape(num)}{escape(o['title'])} [dim]p. {o['page']}[/dim]")


def reader_pages(pages: list[dict]) -> None:
    for p in pages:
        console.rule(f"[dim]page {p['page']}[/dim]")
        console.print(escape(p["text"]))


def reader_section(sec: dict) -> None:
    a, b = sec["pages"]
    console.rule(f"[bold]{escape(sec['title'])}[/bold] [dim]pp. {a}-{b}[/dim]" if a != b else
                 f"[bold]{escape(sec['title'])}[/bold] [dim]p. {a}[/dim]")
    console.print(escape(sec["text"]))


def reader_find(hits: list[dict], query: str) -> None:
    if not hits:
        console.print(f"[dim]{escape(query)!s} does not appear in the text.[/dim]")
        return
    for h in hits:
        console.print(f"[bold]p. {h['page']}[/bold]  {escape(h['context'])}", soft_wrap=True)


def reader_figures(figs: list[dict]) -> None:
    if not figs:
        console.print("[dim]No figure or table captions were found.[/dim]")
        return
    table = Table(box=box.SIMPLE_HEAD, show_lines=False)
    for col in ("", "Page", "Caption"):
        table.add_column(col)
    for f in figs:
        table.add_row(escape(f["label"]), str(f["page"]), escape(_clip(f["caption"], 110)))
    console.print(table)


def reader_refs(refs: list[dict]) -> None:
    if not refs:
        console.print("[dim]No reference list was found.[/dim]")
        return
    for r in refs:
        tail = "  ".join(x for x in (f"[green]arXiv {r['arxiv_id']}[/green]" if r.get("arxiv_id") else "",
                                      f"[green]doi {escape(r['doi'])}[/green]" if r.get("doi") else "") if x)
        console.print(f"[dim][{r['n']}][/dim] {escape(_clip(r['text'], 220))} {tail}", soft_wrap=True)


def _answer_panel(text: str, where: str, model: str | None) -> None:
    sub = "  ·  ".join(x for x in (f"model {escape(model)}" if model else "", where) if x)
    console.print(Panel(escape(text.strip()), title="[bold]Answer[/bold]", title_align="left",
                        subtitle=f"[dim]{sub}[/dim]" if sub else None, subtitle_align="right",
                        border_style="cyan", padding=(0, 1)))


def _passage_table(rows: list[tuple[str, str, str]], title: str) -> None:
    t = Table(title=title, expand=True, show_lines=True)
    t.add_column("#", style="bold", width=4, no_wrap=True)
    t.add_column("Where", style="dim", no_wrap=True)
    t.add_column("Passage", ratio=1)
    for n, where, text in rows:
        t.add_row(n, where, text)
    console.print(t)


def reader_answer(res: dict) -> None:
    if res.get("answer"):
        where = "on this machine" if res.get("local") else "sent to Ollama"
        _answer_panel(res["answer"], where, res.get("model"))
    if res.get("note"):
        console.print(f"[bold yellow]![/bold yellow] [yellow]{escape(res['note'])}[/yellow]", soft_wrap=True)
    if not res.get("passages"):
        console.print("[dim]No passage of the paper matches that question.[/dim]")
        return
    rows = []
    for p in res["passages"]:
        who = "note added by an AI agent" if p.get("by_agent") else "your note"
        where = (who + (f", p. {p['page']}" if p.get("page") else "")) if p.get("note_id") else f"p. {p['page']}"
        rows.append((f"\\[{p['n']}]", escape(where), escape(_clip(p["text"], 400))))
    _passage_table(rows, "Passages" if res.get("answer") else "From the paper")
    if res.get("retrieval"):
        console.print(f"[dim]Found by {escape(res['retrieval'].replace('bm25', 'keyword search (BM25)'))}.[/dim]", soft_wrap=True)


def notes_table(items: list[dict]) -> None:
    if not items:
        console.print("[dim]No notes yet. Add one: kx notes add 1706.03762 \"...\" --page 3[/dim]")
        return
    table = Table(box=box.SIMPLE_HEAD)
    for col in ("Id", "Paper", "Page", "Kind", "Note", "Tags", "By"):
        table.add_column(col)
    for n in items:
        body = n.get("text") or ""
        if n.get("quote"):
            body = f"“{_clip(n['quote'], 60)}” {body}".strip()
        table.add_row(escape(n["id"]), escape(n["paper"]), str(n.get("page") or ""), escape(n.get("kind") or ""),
                      escape(_clip(body, 80)), escape(" ".join("#" + t for t in n.get("tags") or [])),
                      "AI agent" if n.get("source") == "agent" else "you")
    console.print(table)


def note_detail(n: dict) -> None:
    where = f"  p. {n['page']}" if n.get("page") else ""
    by = "  [yellow]added by an AI agent[/yellow]" if n.get("source") == "agent" else ""
    console.print(f"[bold]{escape(n['id'])}[/bold]  {escape(n['paper'])}{where}  [dim]{escape(n.get('kind') or '')}[/dim]{by}")
    if n.get("quote"):
        console.print(f"[italic]“{escape(n['quote'])}”[/italic]")
    if n.get("text"):
        console.print(escape(n["text"]))
    if n.get("tags"):
        console.print("[dim]" + escape(" ".join("#" + t for t in n["tags"])) + "[/dim]")
    console.print(f"[dim]created {escape(n['created'])}  ·  updated {escape(n['updated'])}[/dim]")


def compare_view(d: dict) -> None:
    papers = d.get("papers") or []
    table = Table(box=box.SIMPLE_HEAD, title="Papers")
    for col in ("", "arXiv", "Title", "Year", "Version"):
        table.add_column(col)
    for p in papers:
        table.add_row(escape(p.get("ref", "")), escape(p.get("arxiv_id") or ""), escape(_clip(p.get("title") or "", 60)),
                      escape(str(p.get("published") or "")[:4]), escape(str((p.get("version") or {}).get("compared") or "")))
    console.print(table)
    refs = [p.get("ref") for p in papers]
    full = (d.get("full_text") or {}).get("papers") or {}
    for label, rows in (("Datasets", d.get("datasets") or []), ("Metrics", d.get("metrics") or [])):
        if not rows:
            continue
        t = Table(box=box.SIMPLE_HEAD, title=label + (" (abstract ✓, full-text pages)" if full else " (named in the abstract)"))
        t.add_column(label[:-1])
        for r in refs:
            t.add_column(escape(r))
        for row in rows:
            cells = []
            for r in refs:
                a = "✓" if r in (row.get("papers") or {}) else ""
                pages = (full.get(r) or {}).get("mentions", {}).get(row.get("name"))
                cells.append((a + " " if a else "") + (f"p. {', '.join(map(str, pages[:6]))}" if pages else ""))
            t.add_row(escape(row.get("name") or ""), *[escape(c.strip()) for c in cells])
        console.print(t)
    if d.get("results"):
        t = Table(box=box.SIMPLE_HEAD, title="Results that can be set side by side")
        for col in ("Dataset / task", "Metric", *refs):
            t.add_column(escape(col))
        for r in d["results"]:
            vals = r.get("values") or {}
            arrow = {"higher": " ↑", "lower": " ↓"}.get(r.get("direction") or "", "")
            t.add_row(escape(" ".join(str(x) for x in (r.get("dataset"), r.get("task"), r.get("split")) if x)),
                      escape((r.get("metric") or "") + arrow),
                      *[escape(" ".join(str(x) for x in ((vals.get(ref) or {}).get("value", ""), (vals.get(ref) or {}).get("unit") or "") if x != "")) for ref in refs])
        console.print(t)
    if d.get("unpaired"):
        console.print("[bold]Reported by one paper only[/bold]")
        for u in d["unpaired"][:20]:
            what = " ".join(str(x) for x in (u.get("metric"), u.get("value"), u.get("unit") or "") if x != "")
            where = " ".join(str(x) for x in (u.get("dataset"), u.get("task")) if x)
            why = u.get("reason") or ""
            console.print(f"  {escape(u.get('ref') or '')}: {escape(what)}" + (f" on {escape(where)}" if where else "")
                          + (f"  [dim]({escape(why)})[/dim]" if why else ""), soft_wrap=True)
    if full:
        t = Table(box=box.SIMPLE_HEAD, title="Full text (read on this machine)")
        for col in ("", "Pages", "Sections", "Tables", "Figures", "Refs", "Ablation", "Limitations", "Code"):
            t.add_column(col)
        for r in refs:
            f = full.get(r) or {}
            if f.get("error"):
                t.add_row(escape(r), escape(_clip(f["error"], 60)), "", "", "", "", "", "", "")
                continue
            t.add_row(escape(r), str(f.get("pages", "")), str(f.get("sections", "")), str(f.get("tables", "")),
                      str(f.get("figures", "")), str(f.get("references", "")), "yes" if f.get("has_ablation") else "",
                      "yes" if f.get("has_limitations") else "", escape(", ".join(x.split("/", 3)[-1] for x in f.get("code_links") or [])[:50]))
        console.print(t)
    console.print(f"[dim]{escape(d.get('summary', {}).get('headline') or '')}[/dim]", soft_wrap=True)
    console.print(f"[dim]{escape(d.get('note') or '')} {escape(d.get('results_note') or '')}[/dim]", soft_wrap=True)
    if full:
        console.print(f"[dim]{escape(d['full_text'].get('note') or '')}[/dim]", soft_wrap=True)
