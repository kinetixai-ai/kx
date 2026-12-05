"""`kx mcp`: an MCP server over stdio for open-source agents.

Needs the optional `mcp` package (pip install "kinetixai[mcp]"). Works with
both the 1.x SDK (FastMCP) and 2.x (MCPServer). Tools return JSON; nothing
is printed to stdout except the protocol itself.
"""
from __future__ import annotations

import functools
import inspect
import json
import shutil
import sys
from pathlib import Path

from . import __version__, services

INSTRUCTIONS = (
    "KinetixAI research tools. trending_papers lists what is trending in AI research now, by area. "
    "explain_paper gives a plain-language brief of an arXiv paper (problem, method, results, limits, open "
    "questions). conference_deadlines and venue_details give AI venue deadlines with time zones and sources. "
    "find_researcher looks people up by name or ORCID iD (OpenAlex). search_papers searches arXiv and OpenAlex; "
    "get_paper resolves an arXiv id or DOI. find_code, find_models and find_datasets link a paper (arXiv id) to "
    "GitHub and Hugging Face. list_primers and list_atlas show the KinetixAI catalogues. library_search and "
    "rag_ask work over the user's local library, privately. Results from kinetixai.ai carry as_of and sources: "
    "quote the date and the source when you use them, and never fill in a value a tool did not return."
)

TOOLS = ["trending_papers", "explain_paper", "conference_deadlines", "venue_details", "find_researcher",
         "search_papers", "get_paper", "find_code", "find_models", "find_datasets", "list_primers", "list_atlas",
         "library_search", "rag_ask"]


class MissingMcp(Exception):
    pass


def _server_class():
    try:
        from mcp.server.mcpserver import MCPServer  # mcp >= 2
        return MCPServer
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP  # mcp 1.x
        return FastMCP
    except ImportError:
        raise MissingMcp(
            'the MCP server needs the mcp package: pipx inject kinetixai mcp  '
            '(or pip install "kinetixai[mcp]")'
        )


def _clip(n: int, lo: int = 1, hi: int = 50) -> int:
    return max(lo, min(int(n), hi))


def _safe(fn):
    """Tool results, never tracebacks: a source being down is an answer an
    agent can act on, and a traceback on stderr is noise in the client's log."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - every failure becomes a structured result
            return {"ok": False, "error": str(exc) or exc.__class__.__name__, "warnings": [str(exc)]}
    return wrapper


def build_server():
    Server = _server_class()
    kwargs = {"instructions": INSTRUCTIONS}
    if "version" in inspect.signature(Server.__init__).parameters:  # 2.x reports it in serverInfo
        kwargs["version"] = __version__
    server = Server("kinetixai", **kwargs)

    @server.tool()
    @_safe
    def trending_papers(area: str = "", query: str = "", limit: int = 20) -> dict:
        """Papers trending in AI research now (KinetixAI Research Radar, from Hugging Face Daily Papers, every
        arXiv id checked). Optional area id (e.g. agentic-ai, nlp, vision) and words to match. Includes as_of."""
        return services.trending(area or None, query or None, _clip(limit, 1, 100))

    @server.tool()
    @_safe
    def explain_paper(arxiv_id: str) -> dict:
        """A plain-language brief of one arXiv paper, written from its abstract: one line, simple explanation,
        problem, method steps, results, limitations, open questions, things to try, and views for students,
        engineers, researchers, teachers and leaders."""
        from . import config
        from .api import KinetixApi
        from .net import client
        from .resolve import arxiv_id as parse, base_id
        aid = parse(arxiv_id)
        if not aid:
            return {"ok": False, "error": "not an arXiv id or link"}
        with client() as c:
            data = KinetixApi(config.get("endpoint"), c).explain(base_id(aid))
        data["grounding"] = "arXiv abstract"
        return data

    @server.tool()
    @_safe
    def conference_deadlines(within_days: int = 90, tag: str = "", rank: str = "", limit: int = 30) -> dict:
        """Upcoming AI conference submission deadlines, soonest first, with days left, time zone and the
        source of each date. Optional topic tag (e.g. NLP, Vision, Security) and CORE rank (A*, A, B)."""
        return services.venues(tag=tag or None, rank=rank or None, within_days=max(0, min(int(within_days), 730)),
                               limit=_clip(limit, 1, 200))

    @server.tool()
    @_safe
    def venue_details(venue: str) -> dict:
        """One venue by acronym (e.g. NeurIPS, ACL, CVPR): next deadline, dates, location, call for papers, source."""
        return services.venue(venue)

    @server.tool()
    @_safe
    def find_researcher(query: str, limit: int = 5) -> dict:
        """Researchers by name, ORCID iD or OpenAlex id: affiliation, works, citations, h-index, topics (OpenAlex)."""
        return services.find_researchers(query, _clip(limit, 1, 25))

    @server.tool()
    @_safe
    def list_primers(query: str = "", category: str = "") -> dict:
        """The KinetixAI Primers catalogue: titles, levels, pages, price and links (first 2 pages free to read)."""
        return services.catalogue("primers", query or None, category or None)

    @server.tool()
    @_safe
    def list_atlas(query: str = "", track: str = "") -> dict:
        """The KinetixAI Atlas catalogue of 50-page subject guides: titles, tracks, levels, price and links."""
        return services.catalogue("atlas", query or None, track or None)

    @server.tool()
    @_safe
    def search_papers(query: str, limit: int = 10) -> dict:
        """Search research papers across arXiv and OpenAlex (merged, de-duplicated, ranked by citations)."""
        return services.search_papers(query, _clip(limit))

    @server.tool()
    @_safe
    def get_paper(id: str) -> dict:
        """Full metadata and abstract for one paper, by arXiv id, arXiv/HF URL, or DOI."""
        p = services.get_paper(id)
        return {"paper": p, "found": p is not None, "warnings": []}

    @server.tool()
    @_safe
    def find_code(paper: str, limit: int = 10) -> dict:
        """Code implementations of a paper (arXiv id preferred): the authors' official repo plus GitHub repos by stars."""
        return services.find_code(paper, _clip(limit))

    @server.tool()
    @_safe
    def find_models(query: str, limit: int = 10, sort: str = "downloads") -> dict:
        """Hugging Face models for a search query, or that cite a paper when given an arXiv id. Sort: downloads, likes, trending, updated."""
        return services.find_models(query, _clip(limit), sort=sort)

    @server.tool()
    @_safe
    def find_datasets(query: str, limit: int = 10, sort: str = "downloads") -> dict:
        """Hugging Face datasets for a search query, or that cite a paper when given an arXiv id."""
        return services.find_datasets(query, _clip(limit), sort=sort)

    @server.tool()
    @_safe
    def library_search(query: str, limit: int = 10) -> dict:
        """Search the user's local KinetixAI paper library by keyword (title, authors, abstract, tags)."""
        return services.library_search(query, _clip(limit))

    @server.tool()
    @_safe
    def rag_ask(question: str, k: int = 5, use_llm: bool = True) -> dict:
        """Answer a question from the user's local library with cited passages. Runs on this machine
        (BM25, plus a local Ollama model when available). Run `kx rag index` first."""
        return services.rag_ask(question, k=_clip(k, 1, 20), llm=use_llm)

    return server


def run() -> None:
    build_server().run()  # stdio by default in both SDK versions


# ── Ready-to-paste client configuration ──────────────────────────────────

CLIENTS = {
    "claude-desktop": "Claude Desktop",
    "goose": "Goose",
    "cline": "Cline (VS Code)",
    "continue": "Continue",
    "openhands": "OpenHands",
    "open-webui": "Open WebUI (via mcpo)",
    "cursor": "Cursor",
}


def command_path() -> str:
    """Absolute path to kx, so GUI apps with a short PATH still find it."""
    found = shutil.which("kx")
    if found:
        return str(Path(found).resolve())
    argv0 = Path(sys.argv[0])
    if argv0.name.lower().startswith("kx") and argv0.exists():
        return str(argv0.resolve())
    return "kx"


def _q(s: str) -> str:
    """A double-quoted string that is valid JSON, YAML and TOML (escapes Windows backslashes)."""
    return json.dumps(s)


def _shell_cmd(cmd: str) -> str:
    """The kx path as a shell word: double-quoted when it has spaces
    (C:\\Program Files\\...), which bash, zsh, PowerShell and cmd all accept."""
    return f'"{cmd}"' if any(c.isspace() for c in cmd) else cmd


def config_snippet(client: str, cmd: str | None = None) -> dict:
    cmd = cmd or command_path()
    std = json.dumps({"mcpServers": {"kinetixai": {"command": cmd, "args": ["mcp"]}}}, indent=2)
    home = "~"
    if client in ("claude-desktop",):
        path = {
            "darwin": f"{home}/Library/Application Support/Claude/claude_desktop_config.json",
            "win32": r"%APPDATA%\Claude\claude_desktop_config.json",
        }.get(sys.platform, f"{home}/.config/Claude/claude_desktop_config.json")
        return {"client": client, "file": path, "format": "json", "snippet": std,
                "note": "Merge into mcpServers, then restart Claude Desktop."}
    if client == "cline":
        return {"client": client, "file": "cline_mcp_settings.json (Cline > MCP Servers > Configure)",
                "format": "json", "snippet": std, "note": "Cline reloads the server list on save."}
    if client == "cursor":
        return {"client": client, "file": f"{home}/.cursor/mcp.json (or .cursor/mcp.json in a project)",
                "format": "json", "snippet": std, "note": ""}
    if client == "goose":
        snippet = (
            "extensions:\n"
            "  kinetixai:\n"
            "    name: kinetixai\n"
            "    type: stdio\n"
            f"    cmd: {_q(cmd)}\n"
            "    args: [\"mcp\"]\n"
            "    enabled: true\n"
            "    timeout: 300\n"
        )
        goose_file = (r"%APPDATA%\Block\goose\config\config.yaml" if sys.platform == "win32"
                      else f"{home}/.config/goose/config.yaml")
        return {"client": client, "file": goose_file, "format": "yaml", "snippet": snippet,
                "note": "Or for one session: goose session --with-extension '" + _shell_cmd(cmd) + " mcp'"}
    if client == "continue":
        snippet = (
            "mcpServers:\n"
            "  - name: KinetixAI\n"
            f"    command: {_q(cmd)}\n"
            "    args: [\"mcp\"]\n"
        )
        return {"client": client, "file": f"{home}/.continue/config.yaml", "format": "yaml",
                "snippet": snippet, "note": "MCP tools are available in Continue's agent mode."}
    if client == "openhands":
        snippet = (
            "[mcp]\n"
            f"stdio_servers = [{{ name = \"kinetixai\", command = {_q(cmd)}, args = [\"mcp\"] }}]\n"
        )
        return {"client": client, "file": "config.toml (OpenHands)", "format": "toml", "snippet": snippet,
                "note": "In the OpenHands UI: Settings > MCP > add a stdio server with the same command."}
    if client == "open-webui":
        snippet = f"uvx mcpo --port 8000 -- {_shell_cmd(cmd)} mcp"
        return {"client": client, "file": "terminal", "format": "shell", "snippet": snippet,
                "note": "mcpo exposes the tools as an OpenAPI server. In Open WebUI: Settings > Tools > "
                        "add http://localhost:8000."}
    raise ValueError(f"unknown client {client!r}; choose from: {', '.join(CLIENTS)}")


def info() -> dict:
    try:
        _server_class()
        available = True
    except MissingMcp:
        available = False
    return {"server": "kinetixai", "version": __version__, "transport": "stdio", "tools": TOOLS,
            "mcp_installed": available, "command": [command_path(), "mcp"], "clients": list(CLIENTS)}
