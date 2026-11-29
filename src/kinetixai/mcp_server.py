"""`kx mcp`: an MCP server over stdio for open-source agents.

Needs the optional `mcp` package (pip install "kinetixai[mcp]"). Works with
both the 1.x SDK (FastMCP) and 2.x (MCPServer). Tools return JSON; nothing
is printed to stdout except the protocol itself.
"""
from __future__ import annotations

import functools
import inspect
import json
import logging
import os
import shutil
import sys
from pathlib import Path

from . import __version__, services

INSTRUCTIONS = (
    "KinetixAI research tools. search_papers finds papers across arXiv, Semantic Scholar and OpenAlex. "
    "get_paper resolves an arXiv id or DOI. find_code, find_models and find_datasets link a paper (use its "
    "arXiv id) to GitHub implementations and Hugging Face models and datasets. library_search and rag_ask "
    "work over the user's local paper library; rag_ask answers privately on this machine."
)

TOOLS = ["search_papers", "get_paper", "find_code", "find_models", "find_datasets", "library_search", "rag_ask"]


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
    params = inspect.signature(Server.__init__).parameters
    if "version" in params:  # 2.x reports it in serverInfo
        kwargs["version"] = __version__
    if "log_level" in params:
        # The SDK's default (INFO) logs every request, and httpx logs every URL
        # a tool fetches, into the client's MCP log. Warnings and errors only.
        kwargs["log_level"] = "WARNING"
    server = Server("kinetixai", **kwargs)
    low = getattr(server, "_mcp_server", None)  # 1.x: without this serverInfo.version is the SDK's version
    if "version" not in kwargs and low is not None and hasattr(low, "version"):
        low.version = __version__

    @server.tool()
    @_safe
    def search_papers(query: str, limit: int = 10) -> dict:
        """Search research papers across arXiv, Semantic Scholar and OpenAlex (merged, de-duplicated, ranked by citations)."""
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
    server = build_server()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    server.run()  # stdio by default in both SDK versions


# ── Ready-to-paste client configuration ──────────────────────────────────

CLIENTS = {
    "claude-desktop": "Claude Desktop",
    "goose": "Goose",
    "cline": "Cline (VS Code)",
    "continue": "Continue",
    "openhands": "OpenHands",
    "open-webui": "Open WebUI (via mcpo)",
    "cursor": "Cursor",
    "antigravity": "Antigravity",
}

SERVER_NAME = "kinetixai"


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
    if client == "antigravity":
        return {"client": client, "file": f"{home}/.gemini/config/mcp_config.json",
                "format": "json", "snippet": std,
                "note": "Global config. For one workspace use <workspace>/.agents/mcp_config.json instead. "
                        "Merge into mcpServers, or run: kx mcp --config antigravity --write"}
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


# ── Writing the config for JSON clients ──────────────────────────────────

class ConfigWriteError(Exception):
    pass


def default_config_file(client: str) -> Path | None:
    """Where --write puts the config when --file is not given (JSON clients only)."""
    if client == "antigravity":
        return Path.home() / ".gemini" / "config" / "mcp_config.json"
    if client == "cursor":
        return Path.home() / ".cursor" / "mcp.json"
    if client == "claude-desktop":
        if sys.platform == "darwin":
            return Path.home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
        if sys.platform == "win32" and os.environ.get("APPDATA"):
            return Path(os.environ["APPDATA"]) / "Claude" / "claude_desktop_config.json"
        return Path.home() / ".config" / "Claude" / "claude_desktop_config.json"
    return None


def write_config(client: str, file: Path | str | None = None, cmd: str | None = None) -> dict:
    """Add (or update) only the kinetixai entry under mcpServers in a JSON
    client config. Other servers and keys are kept as they are, an existing
    file is backed up to <file>.bak first, and a file kx cannot parse is left
    untouched."""
    snip = config_snippet(client, cmd)
    if snip["format"] != "json":
        raise ValueError(f"--write supports JSON configs only; {CLIENTS[client]} uses {snip['format']}. "
                         "Paste the printed snippet instead.")
    path = Path(file).expanduser() if file else default_config_file(client)
    if path is None:
        raise ValueError(f"{CLIENTS[client]} has no standard config file; pass --file PATH.")
    entry = json.loads(snip["snippet"])["mcpServers"][SERVER_NAME]
    existed = path.exists()
    data: dict = {}
    original = ""
    if existed:
        if not path.is_file():
            raise ConfigWriteError(f"{path} is not a file.")
        original = path.read_text(encoding="utf-8")
        if original.strip():
            try:
                data = json.loads(original)
            except json.JSONDecodeError as exc:
                raise ConfigWriteError(f"{path} is not valid JSON ({exc.msg}, line {exc.lineno}); "
                                       "left it unchanged. Fix it or paste the snippet by hand.")
        if not isinstance(data, dict):
            raise ConfigWriteError(f"{path} does not hold a JSON object; left it unchanged.")
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ConfigWriteError(f"mcpServers in {path} is not an object; left it unchanged.")
    current = servers.get(SERVER_NAME)
    merged = {**current, **entry} if isinstance(current, dict) else entry  # keep the user's env, disabled, ...
    changed = current != merged
    backup = None
    if changed:
        servers[SERVER_NAME] = merged
        path.parent.mkdir(parents=True, exist_ok=True)
        if existed:
            backup = path.with_name(path.name + ".bak")
            shutil.copy2(path, backup)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if existed:
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    return {"client": client, "file": str(path), "created": not existed, "changed": changed,
            "backup": str(backup) if backup else None, "servers": sorted(servers), "entry": merged}


def info() -> dict:
    try:
        _server_class()
        available = True
    except MissingMcp:
        available = False
    return {"server": "kinetixai", "version": __version__, "transport": "stdio", "tools": TOOLS,
            "mcp_installed": available, "command": [command_path(), "mcp"], "clients": list(CLIENTS)}
