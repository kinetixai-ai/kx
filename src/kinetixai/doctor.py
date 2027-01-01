"""`kx doctor`: what kx can see on this machine, and what to fix."""
from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
import time

import httpx

from . import __version__, auth, config, library, net
from .rag import index as rag_index
from .rag import ollama

EXTRAS = {
    "pypdf": ("rag", "read PDFs for kx rag index"),
    "mcp": ("mcp", "kx mcp server for agents"),
    "keyring": ("keyring", "store your token in the OS keychain"),
}

PROBE_MAX_BYTES = 1024 * 1024
PROBE_DEADLINE = 20.0
PROBES = [
    ("KinetixAI", None),
    ("KinetixAI data", "/data/v1/index.json"),
    ("arXiv", "https://export.arxiv.org/api/query?id_list=1706.03762&max_results=1"),
    ("OpenAlex", "https://api.openalex.org/works?per-page=1"),
    ("Crossref", "https://api.crossref.org/works?rows=1"),
    ("Hugging Face", "https://huggingface.co/api/models?limit=1"),
    ("GitHub", "https://api.github.com/rate_limit"),
]


def _probe(name: str, url: str, c: httpx.Client) -> dict:
    t0 = time.perf_counter()
    try:
        r = c.get(url)
        ms = int((time.perf_counter() - t0) * 1000)
        ok = r.status_code < 500 and r.status_code not in (403, 407)
        return {"name": name, "url": config.redact_url(url), "ok": ok, "status": r.status_code, "ms": ms}
    except httpx.HTTPError as exc:
        return {"name": name, "url": config.redact_url(url), "ok": False, "status": None, "error": exc.__class__.__name__}


def _auth_check(endpoint: str) -> dict:
    try:
        src = auth.source(endpoint)
    except auth.CredentialsRefused as exc:
        return {"signed_in_token": False, "token_source": None, "store": auth.store_name(), "error": str(exc)}
    return {"signed_in_token": src is not None, "token_source": src, "store": auth.store_name()}


def run(offline: bool = False) -> dict:
    cfg = config.load()
    endpoint = cfg["endpoint"].rstrip("/")
    py_ok = sys.version_info >= (3, 10)
    checks: dict = {
        "kx": __version__,
        "python": {"version": platform.python_version(), "ok": py_ok, "executable": sys.executable},
        "os": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "encoding": {"stdout": getattr(sys.stdout, "encoding", None)},
        "paths": {
            "config": str(config.config_path()),
            "data": str(config.data_dir()),
            "library": str(library.library_path()),
            "rag_index": str(rag_index.index_path()),
            "kx": shutil.which("kx"),
        },
        "endpoint": config.redact_url(endpoint),
        "auth": _auth_check(endpoint),
        "library": {"papers": None},
        "extras": {},
        "ollama": {},
        "network": [],
    }
    try:
        checks["library"]["papers"] = len(library.load())
    except library.LibraryError as exc:
        checks["library"]["error"] = str(exc)
    idx = rag_index.load_index()
    checks["library"]["rag_index"] = (
        {"chunks": len(idx.get("chunks", [])), "embed_model": idx.get("embed_model"), "built_at": idx.get("built_at")}
        if idx else None
    )
    for mod, (extra, why) in EXTRAS.items():
        checks["extras"][extra] = {"module": mod, "installed": importlib.util.find_spec(mod) is not None, "for": why}

    url = cfg["ollama_url"]
    why: list = []
    if not ollama.is_local(url) and (offline or not cfg.get("allow_remote_ollama")):
        # --offline promises no network contact; a remote Ollama also needs allow_remote_ollama.
        installed = None
        why.append("skipped: Ollama is set to a non-local address and "
                   + ("--offline was given" if offline else "allow_remote_ollama is false"))
    else:
        installed = ollama.models(url, why=why)
    checks["ollama"] = {
        "note": why[0] if why else None,
        "url": config.redact_url(url),
        "running": installed is not None,
        "local": ollama.is_local(url),
        "binary": shutil.which("ollama"),
        "models": installed or [],
        "answer_model": cfg["ollama_model"],
        "answer_model_ready": ollama.has_model(installed, cfg["ollama_model"]),
        "embed_model": cfg["embed_model"],
        "embed_model_ready": ollama.has_model(installed, cfg["embed_model"]),
    }
    if not offline:
        from .urls import is_loopback
        t = httpx.Timeout(6.0, connect=4.0)
        caps = {"max_bytes": PROBE_MAX_BYTES, "deadline": PROBE_DEADLINE}  # a probe needs only the status
        with net.client(timeout=t, **caps) as c, net.client(timeout=t, direct=is_loopback(endpoint), **caps) as ep_client:
            refused = config.endpoint_refusal() or (config.refusal() and not os.environ.get("KINETIXAI_ENDPOINT"))
            for name, probe in PROBES:
                own = not probe or probe.startswith("/")  # a check against the KinetixAI endpoint itself
                if own and refused:
                    # Same rule as ask/login: never probe the public default in place of a refused setting.
                    checks["network"].append({"name": name, "url": None, "ok": False, "status": None,
                                              "error": "skipped: the configured endpoint or settings file was "
                                                       "refused (see the warning); nothing was sent"})
                    continue
                url = probe or f"{endpoint}/api/auth/me"
                if url.startswith("/"):
                    url = endpoint + url
                # the KinetixAI endpoint probe never goes through a proxy when the endpoint is loopback
                checks["network"].append(_probe(name, url, ep_client if own else c))
    checks["advice"] = advice(checks)
    checks["failed"] = failed(checks)
    checks["ok"] = not checks["failed"]
    return checks


def failed(ch: dict) -> list[str]:
    """The checks that fail (what `kx doctor --strict` exits 1 on). Missing
    optional extras, Ollama and login are advice, not failures."""
    out = []
    if not ch["python"]["ok"]:
        out.append("python")
    if ch["library"].get("error"):
        out.append("library")
    out += [f"network:{n['name']}" for n in ch["network"] if not n["ok"]]
    return out


def advice(ch: dict) -> list[str]:
    out = []
    if not ch["python"]["ok"]:
        out.append("kx needs Python 3.10 or newer.")
    if ch["library"].get("error"):
        out.append(f"Library: {ch['library']['error']}")
    if not ch["paths"]["kx"]:
        out.append("kx is not on PATH. With pipx run `pipx ensurepath`, then open a new terminal.")
    if ch["auth"].get("error"):
        out.append(f"Token file: {ch['auth']['error']}")
    elif not ch["auth"]["signed_in_token"]:
        out.append("Not logged in (only `kx ask` uses an account): create a token at "
                   f"{ch['endpoint']}/account/tokens/ and run `kx login`.")
    if not ch["extras"]["rag"]["installed"]:
        out.append("PDF text for local RAG: pipx inject kinetixai pypdf")
    if not ch["extras"]["mcp"]["installed"]:
        out.append("MCP server for agents: pipx inject kinetixai mcp")
    o = ch["ollama"]
    if not o["running"]:
        out.append("Ollama not running: kx rag ask will return passages, not written answers. "
                   "Install from https://ollama.com and run `ollama serve`.")
    else:
        if not o["answer_model_ready"]:
            out.append(f"ollama pull {o['answer_model']}  (written answers for kx rag ask)")
        if not o["embed_model_ready"]:
            out.append(f"ollama pull {o['embed_model']}  (semantic search for kx rag index)")
    for n in ch["network"]:
        if not n["ok"]:
            out.append(f"{n['name']} unreachable ({n.get('status') or n.get('error')}). "
                       "Check your network, proxy (HTTPS_PROXY) or firewall.")
    if os.name == "nt" and (ch["encoding"]["stdout"] or "").lower() not in ("utf-8", "utf8"):
        out.append("For best output on Windows use Windows Terminal, or set PYTHONUTF8=1.")
    return out


def install_method() -> str:
    """How this kx was installed: pipx, homebrew, a standalone binary, a venv, or pip."""
    exe = sys.executable.replace("\\", "/").lower()
    if getattr(sys, "frozen", False):
        return "standalone binary"
    if "/pipx/" in exe:
        return "pipx"
    if "/cellar/" in exe or "/homebrew/" in exe or "linuxbrew" in exe:
        return "homebrew"
    if "/.kinetixai/" in exe:
        return "kinetixai.ai installer"
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        return "virtual environment"
    return "pip"
