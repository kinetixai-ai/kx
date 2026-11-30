"""`kx mcp`: an MCP server over stdio for open-source agents.

Needs the optional `mcp` package (pip install "kinetixai[mcp]"). Works with
both the 1.x SDK (FastMCP) and 2.x (MCPServer). Tools return JSON; nothing
is printed to stdout except the protocol itself.

Failures follow the MCP spec (server/tools, "Error Handling"): a provider,
network or input failure is a tool execution error, a CallToolResult with
isError true. Its first text block is the same JSON payload as before (with
"ok": false and "error"), structuredContent holds that payload too, and a
second text block says what went wrong in one sentence. Unknown tools and
malformed requests stay JSON-RPC protocol errors (the SDK does that).

rag_ask returns passages from the user's own documents to the agent (and so
to whatever model the agent uses). It answers only when the server was
started with --private-rag; otherwise it returns an error that says how to
turn it on.

build_primer and convert_document read and write local files, so they are
off by default and not even listed in tools/list. `kx mcp --allow-file-tools`
(or KX_MCP_FILE_TOOLS=1, or `kx config set mcp_file_tools on`) turns them on,
and then they read only inside the directories given with --allow-dir (or
KX_ALLOWED_DIRS / `allowed_dirs`) and write only under --output-dir (default:
the first allowed directory). See kinetixai.safety.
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
    "KinetixAI research and publishing tools. search_papers finds papers across arXiv, Semantic Scholar and OpenAlex. "
    "get_paper resolves an arXiv id or DOI. find_code, find_models and find_datasets link a paper (use its "
    "arXiv id) to GitHub implementations and Hugging Face models and datasets. library_search searches the "
    "user's local paper library. rag_ask answers from passages of the user's own documents; it only works when "
    "the user started the server with --private-rag. search_verified_papers returns only domain-relevant "
    "sources for a topic. A failed call comes back with isError true and an error message; partial results "
    "from the sources that did answer are kept."
)
FILE_TOOLS_INSTRUCTIONS = (
    " build_primer compiles a 'Story to Silicon' A4 primer (PDF, PNG, PPTX, JSON) from a topic; "
    "convert_document does the same from an existing deck, paper or repo. Local paths must be RELATIVE to the "
    "directories the user authorized; outputs are written under the user's output folder. Both can borrow YOUR "
    "model for the writing by passing engine='mcp', which needs no API key on the user's machine."
)

PRIVATE_RAG_FLAG = "--private-rag"
FILE_TOOLS_FLAG = "--allow-file-tools"
ALLOW_DIR_FLAG = "--allow-dir"
OUTPUT_DIR_FLAG = "--output-dir"

# Listed by default. FILE_TOOLS read and write local files and are listed
# only when the server was started with --allow-file-tools.
TOOLS = ["search_papers", "get_paper", "find_code", "find_models", "find_datasets", "library_search",
         "rag_ask", "search_verified_papers"]
FILE_TOOLS = ["build_primer", "convert_document"]
ALL_TOOLS = TOOLS + FILE_TOOLS

# Bounds on what one MCP call may ask for.
MAX_PAGES = 42
MAX_IMAGES = 42
MAX_COPIES = 5


def listed_tools(allow_file_tools: bool = False) -> list[str]:
    return list(ALL_TOOLS) if allow_file_tools else list(TOOLS)


def file_tools_enabled(flag: bool = False) -> bool:
    """On with --allow-file-tools, KX_MCP_FILE_TOOLS=1 or `mcp_file_tools on`."""
    if flag:
        return True
    if os.environ.get("KX_MCP_FILE_TOOLS", "").strip().lower() in ("1", "true", "on", "yes"):
        return True
    from . import config
    return config.get("mcp_file_tools", "off") == "on"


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


class ToolInputError(ValueError):
    """A tool argument the agent can fix (empty query, unknown sort, ...)."""


def _need_text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ToolInputError(f"{name} must not be empty.")
    return value.strip()


def _error_result(tool: str, message: str, payload: dict | None = None):
    """A tool execution error (isError true). The payload keeps every field a
    successful call would have, plus ok/error/warnings, so a consumer that
    parses the JSON (structuredContent or the first text block) keeps working."""
    from mcp.types import CallToolResult  # same import path in SDK 1.x and 2.x

    data = dict(payload or {})
    warnings = list(data.get("warnings") or [])
    data.update({"ok": False, "error": message, "warnings": warnings or [message]})
    return CallToolResult.model_validate({
        "content": [
            {"type": "text", "text": json.dumps(data, indent=2, ensure_ascii=False)},
            {"type": "text", "text": f"{tool} failed: {message}"},
        ],
        "structuredContent": data,
        "isError": True,
    })


def _tool(check=None):
    """Run a tool and turn failures into tool execution errors, never
    tracebacks. `check(result)` returns an error message when a result that
    came back without an exception is still a failure (every source down)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                result = fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - every failure becomes a structured result
                return _error_result(fn.__name__, str(exc) or exc.__class__.__name__)
            if not isinstance(result, dict):  # already a CallToolResult
                return result
            message = check(result) if check else None
            if message:
                return _error_result(fn.__name__, message, result)
            return result
        return wrapper
    return deco


def _all_failed(result: dict, attempted: int, *keys: str) -> str | None:
    """Nothing found and every source that was asked failed: an error, not an
    empty answer. Partial failures stay successes with warnings."""
    if any(result.get(k) for k in keys):
        return None
    warnings = result.get("warnings") or []
    if warnings and len(warnings) >= attempted:
        return "no source could be reached: " + "; ".join(warnings)
    return None


def _check_search(result: dict) -> str | None:
    from .sources import aggregate
    return _all_failed(result, len(aggregate.SOURCES), "papers")


def _check_code(result: dict) -> str | None:
    # With an arXiv id kx asks Hugging Face and GitHub; otherwise GitHub only.
    return _all_failed(result, 2 if result.get("arxiv_id") else 1, "repos", "paper")


def _check_hub(result: dict) -> str | None:
    return _all_failed(result, 1, "models", "datasets")


def _check_ok(result: dict) -> str | None:
    """A tool that reports its own failure with ok: false."""
    if result.get("ok") is False:
        return str(result.get("error") or "failed")
    return None


def _sort(sort: str) -> str:
    from .sources import huggingface
    if sort not in huggingface.SORTS:
        raise ToolInputError(f"sort must be one of: {', '.join(sorted(huggingface.SORTS))}.")
    return sort


def _bounded(value, name: str, lo: int, hi: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ToolInputError(f"{name} must be a whole number.")
    if not lo <= n <= hi:
        raise ToolInputError(f"{name} must be between {lo} and {hi}.")
    return n


def build_server(private_rag: bool = False, allow_file_tools: bool = False,
                 allow_dirs: list[str] | None = None, output_dir: str | None = None):
    Server = _server_class()
    kwargs = {"instructions": INSTRUCTIONS + (FILE_TOOLS_INSTRUCTIONS if allow_file_tools else "")}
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
    @_tool(_check_search)
    def search_papers(query: str, limit: int = 10) -> dict:
        """Search research papers across arXiv, Semantic Scholar and OpenAlex (merged, de-duplicated, ranked by citations)."""
        return services.search_papers(_need_text(query, "query"), _clip(limit))

    @server.tool()
    @_tool()
    def get_paper(id: str) -> dict:
        """Full metadata and abstract for one paper, by arXiv id, arXiv/HF URL, or DOI."""
        from .resolve import arxiv_id, doi
        ident = _need_text(id, "id")
        if not (arxiv_id(ident) or doi(ident)):
            raise ToolInputError(f"{ident!r} is not an arXiv id, arXiv/Hugging Face paper URL or DOI.")
        p = services.get_paper(ident)
        return {"paper": p, "found": p is not None, "warnings": []}

    @server.tool()
    @_tool(_check_code)
    def find_code(paper: str, limit: int = 10) -> dict:
        """Code implementations of a paper (arXiv id preferred): the authors' official repo plus GitHub repos by stars."""
        return services.find_code(_need_text(paper, "paper"), _clip(limit))

    @server.tool()
    @_tool(_check_hub)
    def find_models(query: str, limit: int = 10, sort: str = "downloads") -> dict:
        """Hugging Face models for a search query, or that cite a paper when given an arXiv id. Sort: downloads, likes, trending, updated."""
        return services.find_models(_need_text(query, "query"), _clip(limit), sort=_sort(sort))

    @server.tool()
    @_tool(_check_hub)
    def find_datasets(query: str, limit: int = 10, sort: str = "downloads") -> dict:
        """Hugging Face datasets for a search query, or that cite a paper when given an arXiv id. Sort: downloads, likes, trending, updated."""
        return services.find_datasets(_need_text(query, "query"), _clip(limit), sort=_sort(sort))

    @server.tool()
    @_tool()
    def library_search(query: str, limit: int = 10) -> dict:
        """Search the user's local KinetixAI paper library by keyword (title, authors, abstract, tags)."""
        return services.library_search(_need_text(query, "query"), _clip(limit))

    @server.tool()
    @_tool()
    def rag_ask(question: str, k: int = 5, use_llm: bool = True) -> dict:
        """Answer a question with cited passages from the user's own indexed documents (BM25, plus a local
        Ollama model when available). Only works when the user started the server with --private-rag.
        Run `kx rag index` first."""
        if not private_rag:
            return _error_result(
                "rag_ask",
                "rag_ask is off: it would send passages from the user's own documents to this agent. "
                f"The user can turn it on by starting the server as `kx mcp {PRIVATE_RAG_FLAG}` "
                f"(add \"{PRIVATE_RAG_FLAG}\" to args in the MCP client config).",
                {"question": question, "answer": None, "passages": [], "enabled": False},
            )
        return services.rag_ask(_need_text(question, "question"), k=_clip(k, 1, 20), llm=use_llm)

    # ── Primers ───────────────────────────────────────────────────────────

    @server.tool()
    @_tool(_check_ok)
    def search_verified_papers(topic: str, limit: int = 12) -> dict:
        """Papers that are actually about a topic. Unlike search_papers this filters by
        domain, so 'GPU kernel fusion' does not return tokamak fusion or image fusion.
        Returns the kept sources and a note for every result dropped."""
        from .primers import search as primer_search
        raw = services.search_papers(topic, _clip(limit * 2, 1, 50))
        papers = raw.get("papers") or []
        kept, notes = primer_search.filter_sources(papers, topic, limit=_clip(limit))
        return {"ok": True, "topic": topic, "papers": kept, "dropped": notes,
                "warnings": raw.get("warnings") or []}

    if not allow_file_tools:
        return server
    from .safety import PathPolicy
    policy = PathPolicy.mcp(allow_dirs, output_dir)

    @server.tool()
    @_tool(_check_ok)
    def build_primer(topic: str, pages: int = 8, personas: str = "student",
                     out_dir: str = "primers", engine: str = "mcp",
                     model: str | None = None, pdfs: int = 1, images: int = 0,
                     ppts: int = 0, json_bundles: int = 1,
                     watermark: str = "Narmadya Innovations") -> dict:
        """Build a 'Story to Silicon' A4 primer: research, write, and compile a styled PDF
        (plus optional 300 DPI PNGs, an editable PPTX and a Paper Lab JSON bundle).

        engine='mcp' (the default here) asks YOU to write the pages, so no API key is
        needed on the user's machine; use 'ollama', 'vllm', 'claude', 'gemini' or
        'openai' to run a model directly, or 'outline' for a draft with no model at all.
        out_dir is a folder RELATIVE to the user's authorized output folder.
        Writes files there and returns their paths."""
        return _run_primer(server, policy, topic=_need_text(topic, "topic"), source=None,
                           pages=pages, personas=personas, out_dir=out_dir, engine=engine,
                           model=model, pdfs=pdfs, images=images, ppts=ppts,
                           json_bundles=json_bundles, watermark=watermark)

    @server.tool()
    @_tool(_check_ok)
    def convert_document(source: str, topic: str | None = None, pages: int = 8,
                         personas: str = "professional", out_dir: str = "convert",
                         engine: str = "mcp", model: str | None = None, pdfs: int = 1,
                         images: int = 0, ppts: int = 0, json_bundles: int = 1,
                         watermark: str = "Narmadya Innovations") -> dict:
        """Turn an existing .pptx, .pdf, .md or .txt file, an https GitHub repo URL, or an
        arXiv id/DOI into the same 8-page primer format. A local file path must be RELATIVE
        to a directory the user authorized. Same engine options as build_primer."""
        source = _need_text(source, "source")
        return _run_primer(server, policy, topic=topic or source, source=source, pages=pages,
                           personas=personas, out_dir=out_dir, engine=engine, model=model,
                           pdfs=pdfs, images=images, ppts=ppts, json_bundles=json_bundles,
                           watermark=watermark)

    return server


def _host_sampler(server):
    """A callable that asks the MCP host to run one completion for us.

    Sampling is optional in the protocol and many clients do not implement it,
    so this returns None when it is unavailable rather than failing mid-build.
    """
    try:
        from mcp.server.fastmcp import Context  # noqa: F401
    except ImportError:
        return None

    def sample(system: str, user: str) -> str:
        ctx = None
        for getter in ("get_context", "request_context"):
            try:
                ctx = getattr(server, getter)
                ctx = ctx() if callable(ctx) else ctx
                break
            except Exception:  # noqa: BLE001
                continue
        if ctx is None:
            raise RuntimeError("no request context: this client does not expose sampling")
        import anyio

        async def _ask() -> str:
            result = await ctx.session.create_message(
                messages=[{"role": "user",
                           "content": {"type": "text", "text": user}}],
                system_prompt=system,
                max_tokens=16000,
            )
            content = getattr(result, "content", None)
            text = getattr(content, "text", None)
            if not text:
                raise RuntimeError("the host returned no text")
            return text

        return anyio.from_thread.run(_ask) if _in_worker_thread() else anyio.run(_ask)

    return sample


def _in_worker_thread() -> bool:
    try:
        import anyio.from_thread
        anyio.from_thread.threadlocals.current_async_backend  # noqa: B018
        return True
    except Exception:  # noqa: BLE001
        return False


def _run_primer(server, policy, *, topic, source, pages, personas, out_dir, engine, model,
                pdfs, images, ppts, json_bundles, watermark) -> dict:
    """Shared body for build_primer and convert_document."""
    from .primers import builder as primer_builder, engines as primer_engines

    pages = _bounded(pages, "pages", 1, MAX_PAGES)
    pdfs = _bounded(pdfs, "pdfs", 0, MAX_COPIES)
    images = _bounded(images, "images", 0, MAX_IMAGES)
    ppts = _bounded(ppts, "ppts", 0, MAX_COPIES)
    json_bundles = _bounded(json_bundles, "json_bundles", 0, MAX_COPIES)
    out_dir = _need_text(out_dir, "out_dir")
    # Refuse a bad path before any model is asked to write anything.
    policy.output_dir(out_dir, create=False)

    engine = primer_engines.canonical(engine)
    if engine == "mcp":
        sampler = _host_sampler(server)
        if sampler is None:
            return {"ok": False, "error": "this MCP client does not support sampling; "
                                          "pass engine='ollama', 'vllm', 'claude', "
                                          "'gemini', 'openai' or 'outline'.",
                    "warnings": []}
        primer_engines.set_sampler(sampler)

    req = primer_builder.BuildRequest(
        topic=topic, source=source, pages=int(pages),
        personas=[p.strip() for p in str(personas).split(",") if p.strip()],
        pdfs=int(pdfs), images=int(images), ppts=int(ppts), jsons=int(json_bundles),
        watermark=watermark, engine=engine, model=model, out_dir=out_dir, copy_to=None,
        policy=policy)
    try:
        result = primer_builder.build(req)
    finally:
        if engine == "mcp":
            primer_engines.set_sampler(None)
    return {"ok": True, **result.to_dict()}



def run(private_rag: bool = False, allow_file_tools: bool = False,
        allow_dirs: list[str] | None = None, output_dir: str | None = None) -> None:
    server = build_server(private_rag=private_rag, allow_file_tools=file_tools_enabled(allow_file_tools),
                          allow_dirs=allow_dirs, output_dir=output_dir)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    server.run()  # stdio by default in both SDK versions


# ── Ready-to-paste client configuration ──────────────────────────────────

CLIENTS = {
    "claude-desktop": "Claude Desktop",
    "claude-code": "Claude Code",
    "goose": "Goose",
    "cline": "Cline (VS Code)",
    "continue": "Continue",
    "openhands": "OpenHands",
    "open-webui": "Open WebUI (via mcpo)",
    "cursor": "Cursor",
    "antigravity": "Antigravity",
    "gemini-cli": "Gemini CLI",
    "codex": "OpenAI Codex CLI",
    "vscode": "VS Code (GitHub Copilot agent mode)",
    "zed": "Zed",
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


def server_args(private_rag: bool = False, allow_file_tools: bool = False,
                allow_dirs: list[str] | None = None, output_dir: str | None = None) -> list[str]:
    args = ["mcp", "serve"]
    if private_rag:
        args.append(PRIVATE_RAG_FLAG)
    if allow_file_tools:
        args.append(FILE_TOOLS_FLAG)
        for d in allow_dirs or []:
            args += [ALLOW_DIR_FLAG, str(d)]
        if output_dir:
            args += [OUTPUT_DIR_FLAG, str(output_dir)]
    return args


def config_snippet(client: str, cmd: str | None = None, private_rag: bool = False,
                   allow_file_tools: bool = False, allow_dirs: list[str] | None = None,
                   output_dir: str | None = None) -> dict:
    cmd = cmd or command_path()
    args = server_args(private_rag, allow_file_tools, allow_dirs, output_dir)
    std = json.dumps({"mcpServers": {"kinetixai": {"command": cmd, "args": args}}}, indent=2)
    args_flow = json.dumps(args)  # ["mcp"] is valid JSON, YAML flow and TOML
    words = " ".join(_shell_cmd(a) for a in args)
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
        # Cursor's field table marks "type" as required (its examples leave it out).
        cur = json.dumps({"mcpServers": {"kinetixai": {"type": "stdio", "command": cmd, "args": args}}}, indent=2)
        return {"client": client, "file": f"{home}/.cursor/mcp.json (or .cursor/mcp.json in a project)",
                "format": "json", "snippet": cur,
                "note": "Merge into mcpServers, or run: kx mcp --config cursor --write"}
    if client == "claude-code":
        snippet = f"claude mcp add --transport stdio --scope user kinetixai -- {_shell_cmd(cmd)} {words}"
        return {"client": client, "file": "terminal", "format": "shell", "snippet": snippet,
                "note": "--scope user stores it in ~/.claude.json for all your projects; use --scope project "
                        "to write .mcp.json in the current project instead."}
    if client == "antigravity":
        return {"client": client, "file": f"{home}/.gemini/config/mcp_config.json",
                "format": "json", "snippet": std,
                "note": "Global config. For one workspace use <workspace>/.agents/mcp_config.json instead. "
                        "Merge into mcpServers, or run: kx mcp --config antigravity --write"}
    if client == "gemini-cli":
        return {"client": client, "file": f"{home}/.gemini/settings.json (or .gemini/settings.json in a project)",
                "format": "json", "snippet": std,
                "note": "Merge into mcpServers, or run: kx mcp --config gemini-cli --write"}
    if client == "codex":
        snippet = ("[mcp_servers.kinetixai]\n"
                   f"command = {_q(cmd)}\n"
                   f"args = {args_flow}\n")
        return {"client": client, "file": f"{home}/.codex/config.toml", "format": "toml",
                "snippet": snippet, "note": "Codex CLI reads MCP servers from config.toml."}
    if client == "vscode":
        snippet = json.dumps({"servers": {"kinetixai": {"type": "stdio", "command": cmd, "args": args}}}, indent=2)
        return {"client": client, "file": ".vscode/mcp.json (workspace) or user settings.json",
                "format": "json", "snippet": snippet,
                "note": "Then pick Agent mode in Copilot Chat and the kx tools appear."}
    if client == "zed":
        snippet = json.dumps({"context_servers": {"kinetixai": {"command": {"path": cmd, "args": args}}}}, indent=2)
        return {"client": client, "file": f"{home}/.config/zed/settings.json",
                "format": "json", "snippet": snippet, "note": "Merge into context_servers."}
    if client == "goose":
        snippet = (
            "extensions:\n"
            "  kinetixai:\n"
            "    name: kinetixai\n"
            "    type: stdio\n"
            f"    cmd: {_q(cmd)}\n"
            f"    args: {args_flow}\n"
            "    enabled: true\n"
            "    timeout: 300\n"
        )
        goose_file = (r"%APPDATA%\Block\goose\config\config.yaml" if sys.platform == "win32"
                      else f"{home}/.config/goose/config.yaml")
        return {"client": client, "file": goose_file, "format": "yaml", "snippet": snippet,
                "note": "Or for one session: goose session --with-extension '" + _shell_cmd(cmd) + f" {words}'"}
    if client == "continue":
        snippet = (
            "mcpServers:\n"
            "  - name: KinetixAI\n"
            f"    command: {_q(cmd)}\n"
            f"    args: {args_flow}\n"
        )
        return {"client": client, "file": f"{home}/.continue/config.yaml", "format": "yaml",
                "snippet": snippet, "note": "MCP tools are available in Continue's agent mode."}
    if client == "openhands":
        snippet = (
            "[mcp]\n"
            f"stdio_servers = [{{ name = \"kinetixai\", command = {_q(cmd)}, args = {args_flow} }}]\n"
        )
        return {"client": client, "file": "config.toml (OpenHands)", "format": "toml", "snippet": snippet,
                "note": "In the OpenHands UI: Settings > MCP > add a stdio server with the same command."}
    if client == "open-webui":
        snippet = f"uvx mcpo --port 8000 -- {_shell_cmd(cmd)} {words}"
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
    if client == "gemini-cli":
        return Path.home() / ".gemini" / "settings.json"
    if client == "claude-desktop":
        if sys.platform == "darwin":
            return Path.home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
        if sys.platform == "win32" and os.environ.get("APPDATA"):
            return Path(os.environ["APPDATA"]) / "Claude" / "claude_desktop_config.json"
        return Path.home() / ".config" / "Claude" / "claude_desktop_config.json"
    return None


def write_config(client: str, file: Path | str | None = None, cmd: str | None = None,
                 private_rag: bool = False, allow_file_tools: bool = False,
                 allow_dirs: list[str] | None = None, output_dir: str | None = None) -> dict:
    """Add (or update) only the kinetixai entry under mcpServers in a JSON
    client config. Other servers and keys are kept as they are, an existing
    file is backed up to <file>.bak first, and a file kx cannot parse is left
    untouched."""
    snip = config_snippet(client, cmd, private_rag, allow_file_tools, allow_dirs, output_dir)
    if snip["format"] != "json":
        how = "Run the printed command instead." if snip["format"] == "shell" else "Paste the printed snippet instead."
        raise ValueError(f"--write supports JSON configs only; {CLIENTS[client]} uses {snip['format']}. {how}")
    if "mcpServers" not in json.loads(snip["snippet"]):
        raise ValueError(f"--write supports mcpServers configs only; {CLIENTS[client]} nests servers "
                         "differently. Paste the printed snippet instead.")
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


def info(private_rag: bool = False, allow_file_tools: bool = False,
         allow_dirs: list[str] | None = None, output_dir: str | None = None) -> dict:
    try:
        _server_class()
        available = True
    except MissingMcp:
        available = False
    enabled = file_tools_enabled(allow_file_tools)
    data = {"server": "kinetixai", "version": __version__, "transport": "stdio",
            "tools": listed_tools(enabled), "mcp_installed": available,
            "command": [command_path(), *server_args(private_rag, allow_file_tools, allow_dirs, output_dir)],
            "private_rag": private_rag, "file_tools": enabled, "clients": list(CLIENTS)}
    if enabled:
        from .safety import PathPolicy
        pol = PathPolicy.mcp(allow_dirs, output_dir)
        data["allowed_dirs"] = [str(p) for p in pol.input_roots]
        data["output_dir"] = str(pol.output_base) if pol.output_base else None
    return data
