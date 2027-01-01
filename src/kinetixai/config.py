"""User configuration and per-user directories.

Settings live in a small JSON file in the OS config directory; the paper
library and the local RAG index live in the OS data directory. Both come
from platformdirs, so they land in the right place on each OS:

  Linux    ~/.config/kinetixai          ~/.local/share/kinetixai
  macOS    ~/Library/Application Support/kinetixai (both)
  Windows  %LOCALAPPDATA%\\kinetixai (both)

KX_CONFIG_DIR and KX_DATA_DIR override them (handy for tests and for
keeping a project-specific library).
"""
from __future__ import annotations

import errno
import json
import os
import re
import stat
import sys
from pathlib import Path
from urllib.parse import urlsplit

from platformdirs import user_config_dir, user_data_dir

APP = "kinetixai"
DEFAULTS: dict = {
    "endpoint": "https://kinetixai.ai",
    "limit": 10,
    "ollama_url": "http://localhost:11434",
    "ollama_model": "llama3.1",
    "embed_model": "nomic-embed-text",
    # Agent (MCP --private-rag) requests send document text to Ollama only when
    # it is on this machine, unless the user sets this to true.
    "allow_remote_ollama": False,
    "update_check": "on",
}
MAX_CONFIG_BYTES = 1024 * 1024
INT_KEYS = {"limit"}
BOOL_KEYS = {"allow_remote_ollama"}
URL_KEYS = {"endpoint", "ollama_url"}
TOKEN_STORES = {"auto", "file"}
KEYS = set(DEFAULTS) | {"token_store"}
_warned: set[str] = set()
_refusal: list[str] = []   # why config.json was ignored in this process, if it was
_endpoint_refusal: list[str] = []  # why a configured endpoint was refused on the last load


def endpoint_refusal() -> str | None:
    """Set when the user configured an endpoint (settings file or KINETIXAI_ENDPOINT)
    that kx refused: callers that would send a token or question fail closed
    instead of silently using the public default endpoint."""
    return _endpoint_refusal[-1] if _endpoint_refusal else None


class ConfigRefused(Exception):
    """config.json exists but is not trusted; message is path-free."""


def refusal() -> str | None:
    """Why the settings file was ignored (defaults used), or None."""
    return _refusal[-1] if _refusal else None


# ── Masking (a backstop: kx's own URL output goes through redact_url) ────
# Linear time: the text is split into tokens on whitespace, quotes, '<', '>', '|'
# and '`'; each token is scanned with find/rfind only (no backtracking regex).
_TOKEN_SPLIT = re.compile(r"([\s'\"<>|`]+)")
_SCHEME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+.-")
_HOST_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-")
MAX_MASK_TOKEN = 64 * 1024


_IPV6_CHARS = frozenset("0123456789abcdefABCDEF:.")


def _plain_host(h: str) -> bool:
    """A host that cannot hold user info: a dotted name, an IPv4 address,
    [IPv6] or localhost, WITHOUT a port (a ':digits' could be a password)."""
    if h.startswith("["):
        return h.endswith("]") and ":" in h and set(h[1:-1]) <= _IPV6_CHARS
    if ":" in h or "@" in h:
        return False
    if h == "localhost":
        return True
    return "." in h and not h.startswith(".") and not h.endswith(".") and set(h) <= _HOST_CHARS


def _mask_bare(part: str) -> str:
    """'u:pw@host' (no scheme): hide up to the last '@' when a ':' precedes it.
    E-mail addresses (no ':') and BibTeX '@entries' are kept."""
    at = part.rfind("@")
    left = part[:at]
    if at > 0 and ":" in left and not left.startswith("@"):
        return "***" + part[at:]
    return part


def _mask_token(tok: str) -> str:
    """The rule (see SECURITY.md). It errs towards hiding too much:
    - text before the first scheme ('scheme://') is treated as bare text: hidden
      up to its last '@' when a ':' comes before that '@' (u:p/x@https://h);
    - after the first '://', everything up to the LAST '@' in the token is
      hidden, with one exception: the token has exactly one '://', the first
      '/' after it ends a plain host without a port (dotted name, IPv4, [IPv6]
      or localhost), and every '@' comes after that '/'. Then the '@' is in the
      path or query (https://medium.com/@user, https://x.org/a?e=a@b.org) and
      the token is kept.
    Over-masking (kept short of the real host): host:port/...@..., nested URLs
    in a query, a '?' before the first '/'. Not covered: a password containing
    whitespace or one of the separators, and a token used as a user name
    without ':' in text without a scheme (indistinguishable from an e-mail)."""
    if "@" not in tok:
        return tok
    if len(tok) > MAX_MASK_TOKEN:
        return "***" if ":" in tok else tok
    i = tok.find("://")
    if i <= 0:
        return _mask_bare(tok)
    k = i
    while k > 0 and tok[k - 1] in _SCHEME_CHARS:
        k -= 1
    prefix, url = tok[:k], tok[k:]
    if "@" in prefix:
        prefix = _mask_bare(prefix)
    j = url.find("://")
    pre, rest = url[:j + 3], url[j + 3:]
    at = rest.rfind("@")
    if at < 0:
        return prefix + url
    slash = rest.find("/")
    if ("://" not in rest and 0 <= slash < rest.find("@") and _plain_host(rest[:slash])):
        return prefix + url
    return prefix + pre + "***" + rest[at:]


def mask(text: str) -> str:
    """Hide user info (user:password, or a token used as the user name) in
    URL-shaped tokens in free text. Linear in the length of the text."""
    text = str(text)
    if _ENC_AT.search(text):
        text = _decode_at(text)  # shown as '@' after masking: a backstop may change text
    if "@" not in text:
        return text
    parts = _TOKEN_SPLIT.split(text)
    return "".join(p if (n % 2 or "@" not in p) else _mask_token(p) for n, p in enumerate(parts))


_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


_BIDI = frozenset("\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")


def _printable(v: str) -> str:
    """No terminal escape sequences, C0/C1 control characters or bidirectional
    overrides from user values (they could disguise what is shown)."""
    v = _ANSI.sub("", v)
    return "".join(c for c in v if c >= " " and not ("\x7f" <= c <= "\x9f") and c not in _BIDI)


def describe(value) -> str:
    """A safe stand-in for a URL-like value the user gave that kx rejects: the
    scheme, host and path are shown, but everything before the last '@', and
    any ?query or #fragment, is replaced by ***, and control characters and
    terminal escape sequences are removed."""
    v = _printable(str(value)).strip()
    scheme, sep, rest = v.partition("://")
    if not sep or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9+.\-]*", scheme):
        scheme, sep, rest = "", "", v  # 'u:pw@https://h': no real scheme, so mask from the start
    # Everything up to the LAST '@' anywhere may be user info: a password can hold
    # '?', '#' or '/', so do this before looking for a query or fragment.
    last = None
    for last in _AT.finditer(rest):  # an encoded '@' (%40, %2540) hides like a real one
        pass
    if last is not None:
        rest = "***@" + rest[last.end():]
    cut = re.search(r"[?#]", rest)
    if cut:
        rest = rest[:cut.start() + 1] + "***"
    return (scheme + sep) + rest


def redact_url(url):
    """A URL with any password replaced by ***, for display."""
    if not isinstance(url, str) or not _AT.search(url):
        return url
    if _ENC_AT.search(url):
        return describe(url)
    if any(c in url for c in "?#\\") or url.count("@") > 1:
        return describe(url)  # urlsplit would cut user info at '?' or '#': mask everything before the last '@'
    try:
        p = urlsplit(url)
        if p.password is None and p.username is None:
            # '@' present but not seen as user info (a '/' inside the password moves the
            # authority's end): mask everything before the last '@' rather than show it.
            return describe(url)
        host = p.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        # Both parts hidden: a token is sometimes put in the user name (https://TOKEN@host).
        netloc = f"***@{host}" + (f":{p.port}" if p.port else "")
        return p._replace(netloc=netloc).geturl()
    except ValueError:
        return "(invalid URL)"


def display(cfg: dict) -> dict:
    """Settings for printing: URL passwords masked."""
    return {k: (redact_url(v) if k in URL_KEYS else v) for k, v in cfg.items()}


def _warn(msg: str) -> None:
    """One warning per message per process, on stderr (never stdout: MCP uses it)."""
    msg = _printable(mask(msg))  # a backstop: values in warnings are already described
    if msg not in _warned:
        _warned.add(msg)
        print(f"warning: {msg}", file=sys.stderr)


def url_problem(key: str, value) -> str | None:
    """Why `value` cannot be the URL setting `key` (kinetixai.urls decides what is
    ambiguous). The KinetixAI endpoint never takes user:password@ (httpx would
    send it as Basic auth instead of the token); ollama_url only for a remote host."""
    from . import urls
    if key == "ollama_url":
        why = urls.problem(value, userinfo=True)
        if not why and urls.has_userinfo(value) and urls.is_loopback(value):
            why = "it contains a user name or password (before an @), which is only allowed for a remote Ollama"
        return why
    return urls.problem(value)


def valid_url(value) -> bool:
    return url_problem("endpoint", value) is None


def validate(key: str, value):
    """Check a value for `kx config set` (and a stored value on load). Returns
    the cleaned value or raises ValueError with a message for the user."""
    if key not in KEYS:
        raise ValueError(f"unknown setting {key!r}. Settings: {', '.join(sorted(KEYS))}")
    if key in INT_KEYS:
        if isinstance(value, bool) or not str(value).isdigit() or not 1 <= int(value) <= 100:
            raise ValueError(f"{key} must be a whole number from 1 to 100.")
        return int(value)
    if key in BOOL_KEYS:
        if isinstance(value, bool):
            return value
        v = str(value).strip().lower()
        if v in ("true", "yes", "1", "on"):
            return True
        if v in ("false", "no", "0", "off"):
            return False
        raise ValueError(f"{key} must be true or false.")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be text.")
    value = value.strip()
    if key in URL_KEYS:
        why = url_problem(key, value.rstrip("/"))
        if why:
            raise ValueError(f"{key} must be a plain http(s) URL like https://kinetixai.ai; the value given "
                             f"({describe(value)}) is refused: {why}.")
        return value.rstrip("/")
    if key in ("ollama_model", "embed_model") and not _MODEL_NAME.fullmatch(value):
        raise ValueError(f"{key} must be an Ollama model name (letters, digits and . _ : / -, at most 200 "
                         "characters, no '@').")
    if key == "token_store" and value not in TOKEN_STORES:
        raise ValueError("token_store must be auto or file.")
    if key == "update_check" and value not in ("on", "off"):
        raise ValueError("update_check must be on or off.")
    return value


# '@' and its percent-encoded forms (%40, and %2540 decoded once), for hiding
_AT = re.compile(r"@|%(?:25)?40", re.IGNORECASE)
_ENC_AT = re.compile(r"%(?:25)?40", re.IGNORECASE)


def _decode_at(text: str) -> str:
    """For masking only: an encoded '@' is treated as a real one."""
    return _ENC_AT.sub("@", text)


_MODEL_NAME = re.compile(r"[A-Za-z0-9._:/-]{1,200}")


def config_dir() -> Path:
    env = os.environ.get("KX_CONFIG_DIR")
    return Path(env) if env else Path(user_config_dir(APP, appauthor=False))


def data_dir() -> Path:
    env = os.environ.get("KX_DATA_DIR")
    return Path(env) if env else Path(user_data_dir(APP, appauthor=False))


def config_path() -> Path:
    return config_dir() / "config.json"


def _check_config_dir(d: Path) -> None:
    """POSIX: say so when others can add or swap files in kx's config folder."""
    if not hasattr(os, "getuid"):
        return
    try:
        st = os.stat(d)
    except OSError:
        return
    if st.st_mode & 0o022 and not (st.st_mode & stat.S_ISVTX):
        _warn("kx's config folder can be changed by other OS users; run `chmod 700` on it "
              "(`kx doctor` shows where it is).")


def _stored(strict: bool = False) -> dict:
    path = config_path()
    _refusal.clear()  # re-checked on every load: a fixed file is trusted again
    try:
        # Same rules as the library and index: a config another user owns or can
        # change (it picks where kx sends text, e.g. ollama_url) is not used.
        raw = read_private_bytes(path, MAX_CONFIG_BYTES, strict="writable")
        _check_config_dir(path.parent)
    except UnsafeFile as exc:
        if strict:
            raise ConfigRefused(f"the settings file {exc}")
        _refusal.append(f"the settings file {exc}")
        _warn(f"the settings file {exc}; using the default settings.")
        return {}
    if raw is None:
        return {}
    try:
        data = json.loads(raw.decode("utf-8"))
        problem = None if isinstance(data, dict) else "does not hold a JSON object"
    except (ValueError, TypeError):
        problem = "is not valid JSON"
    if problem:
        # Treated like any other refusal: reported to agents, and `config set`
        # will not overwrite it (that would drop every other setting).
        if strict:
            raise ConfigRefused(f"the settings file (config.json) {problem}")
        _refusal.append(f"the settings file (config.json) {problem}")
        _warn(f"kx's settings file (config.json) {problem}; using the default settings.")
        return {}
    return data


def load() -> dict:
    _endpoint_refusal.clear()
    cfg = dict(DEFAULTS)
    for key, value in _stored().items():
        if key not in KEYS:
            continue  # unknown keys are kept in the file but ignored
        try:
            cfg[key] = validate(key, value)
        except ValueError as exc:
            if key == "endpoint":
                _endpoint_refusal.append("the endpoint in kx's settings file was refused")
            _warn(f"ignoring {key} in kx's settings file (config.json): {exc} "
                  f"Using {DEFAULTS.get(key, 'the default')!r}.")
    # environment wins, so CI and scripts can override without writing a file
    env = os.environ.get("KINETIXAI_ENDPOINT")
    if env:
        why = url_problem("endpoint", env.strip().rstrip("/"))
        if not why:
            cfg["endpoint"] = env.strip().rstrip("/")
            _endpoint_refusal.clear()  # a valid environment value wins
        else:
            _endpoint_refusal.append("KINETIXAI_ENDPOINT was refused")
            _warn(f"ignoring KINETIXAI_ENDPOINT: the value given ({describe(env)}) is refused: {why}.")
    host = os.environ.get("OLLAMA_HOST")
    if host:
        url = normalise_ollama(host)
        why = url_problem("ollama_url", url)
        if not why:
            cfg["ollama_url"] = url
        else:
            _warn(f"ignoring OLLAMA_HOST: the value given ({describe(url)}) is refused: {why}.")
    from . import urls
    if urls.has_userinfo(cfg["ollama_url"]) and not cfg.get("allow_remote_ollama"):
        _warn("ignoring ollama_url with a user name or password (before an @): that is only used for a remote Ollama with "
              "allow_remote_ollama true. Using the default.")
        cfg["ollama_url"] = DEFAULTS["ollama_url"]
    return cfg


def normalise_ollama(host: str) -> str:
    """OLLAMA_HOST may be '0.0.0.0', '127.0.0.1:11434' or a full URL."""
    host = host.strip().rstrip("/")
    if "://" in host:
        scheme, rest = host.split("://", 1)
        scheme = scheme.lower()  # HTTP://... is http; any other scheme stays and is refused later
    else:
        scheme, rest = "http", host
    if rest.startswith("0.0.0.0"):  # nosec B104 - a client address: 0.0.0.0 is rewritten to localhost
        rest = "localhost" + rest[len("0.0.0.0"):]  # nosec B104
    if ":" not in rest.split("/", 1)[0]:
        rest = rest + ":11434"
    return f"{scheme}://{rest}"


def save(cfg: dict) -> Path:
    path = config_path()
    write_text_atomic(path, json.dumps(cfg, indent=2) + "\n", private=True)
    return path


def get(key: str, default=None):
    return load().get(key, default)


def set_value(key: str, value) -> Path:
    """Raises ConfigRefused (nothing written) when the current file is not
    trusted, so its other settings are never silently dropped."""
    stored = _stored(strict=True)
    stored[key] = value
    return save(stored)


class UnsafeFile(Exception):
    """A private kx file (library, RAG index) that kx will not trust. The
    message says why and never contains the path."""


def read_private_bytes(path: Path, limit: int, follow: bool = False, strict: str | None = None) -> bytes | None:
    """Read a file kx treats as private, through one handle, or refuse.

    None when it does not exist. Raises UnsafeFile when it is a symbolic link
    (unless follow), not a regular file, too large, unreadable, or (POSIX)
    owned by another OS user (never accepted) or writable by every user. An
    owned file that the group or others can read or write is tightened to
    0600 first (kx 0.2.1 wrote 0644, or 0664 under umask 002); if that fails
    for a group-writable file it is refused with the chmod to run.
    Windows has no owner check here: the user profile's ACLs are the boundary.
    """
    nofollow = 0 if follow else getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, os.O_RDONLY | nofollow | getattr(os, "O_BINARY", 0))
    except FileNotFoundError:
        return None
    except OSError as exc:
        if nofollow and exc.errno == errno.ELOOP:
            raise UnsafeFile(f"({Path(path).name}) is a symbolic link; kx does not follow links for its own "
                             "files (dotfile managers such as stow or chezmoi create them). Replace the link "
                             "with the file itself")
        raise UnsafeFile(f"could not be opened ({exc.strerror or exc.__class__.__name__})")
    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise UnsafeFile(f"could not be checked ({exc.strerror or exc.__class__.__name__})")
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise UnsafeFile("is not a regular file")
    with os.fdopen(fd, "rb") as fh:
        getuid = getattr(os, "getuid", None)
        if getuid is not None:
            name = Path(path).name
            if st.st_uid != getuid():
                raise UnsafeFile(f"({name}) belongs to another OS user; kx never uses another user's files")
            if strict == "any" and st.st_mode & 0o077:
                # a token readable by others may already have been copied
                raise UnsafeFile(f"({name}) can be read or changed by other OS users, so the token in it may "
                                 "have been copied. Revoke it at your endpoint's /account/tokens/ page, delete "
                                 "the file and run `kx login` again")
            if st.st_mode & 0o002:
                raise UnsafeFile(
                    f"({name}) can be changed by every OS user. Shared or Windows-mounted drives (CIFS, "
                    "drvfs) show every file that way: keep KX_DATA_DIR on a local disk. If you trust the "
                    f"file, run `chmod 600 {name}` in its folder (`kx doctor` shows kx's folders)")
            if strict == "writable" and st.st_mode & 0o020:
                # settings decide where kx sends text: a group member may have changed them
                raise UnsafeFile(f"({name}) can be changed by the group. If you trust it, run "
                                 f"`chmod 600 {name}` in its folder")
            if st.st_mode & 0o077:
                try:
                    os.fchmod(fh.fileno(), 0o600)
                    _warn(f"made {name} private (0600); it was readable or writable by other users.")
                except OSError:
                    if st.st_mode & 0o020:
                        raise UnsafeFile(f"({name}) can be changed by the group and could not be made "
                                         f"private; run `chmod 600 {name}` in its folder")
        if st.st_size > limit:
            raise UnsafeFile(f"is larger than {limit // (1024 * 1024)} MiB")
        try:
            data = fh.read(limit + 1)
        except OSError as exc:
            raise UnsafeFile(f"could not be read ({exc.strerror or exc.__class__.__name__})")
    if len(data) > limit:
        raise UnsafeFile(f"is larger than {limit // (1024 * 1024)} MiB")
    return data


def _user_chosen(path: Path) -> bool:
    """KX_DATA_DIR / KX_CONFIG_DIR themselves: folders the user picked (maybe a
    shared project folder), so kx does not change their permissions."""
    for env, fn in (("KX_DATA_DIR", data_dir), ("KX_CONFIG_DIR", config_dir)):
        if os.environ.get(env):
            try:
                if Path(path).absolute() == fn().absolute():
                    return True
            except OSError:
                pass
    return False


def tighten_dir(path: Path) -> None:
    """POSIX: make a kx-owned directory that kx manages 0700 (0.2.1 left 0755).

    Through a handle (O_DIRECTORY | O_NOFOLLOW, then fstat and fchmod), so a
    directory swapped for a link in between is not touched. The setgid bit is
    kept. A KX_DATA_DIR / KX_CONFIG_DIR the user chose is never changed; kx
    says once that others can read it instead."""
    if not hasattr(os, "getuid") or not hasattr(os, "fchmod"):
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or not st.st_mode & 0o077:
            return
        if _user_chosen(Path(path)):
            _warn(f"the folder you chose for kx ({Path(path).name}) can be read by other users; "
                  "kx left its permissions alone (chmod 700 it if it should be private).")
            return
        os.fchmod(fd, 0o700 | (st.st_mode & stat.S_ISGID))
        _warn(f"made kx's {Path(path).name} folder private (0700).")
    except OSError:
        pass
    finally:
        os.close(fd)


def make_private_dirs(folder: Path) -> None:
    """Create folder and any missing parents owner-only (0700). mkdir(parents=True, mode=...) gives
    the mode to the last folder only, so a new parent such as cache/ would follow the umask."""
    missing = []
    p = Path(folder)
    while not p.exists() and p != p.parent:
        missing.append(p)
        p = p.parent
    for d in reversed(missing):
        try:
            d.mkdir(mode=0o700)
        except FileExistsError:
            pass


def write_text_atomic(path: Path, text: str, private: bool = False) -> None:
    """Write via a temp file and os.replace, which is atomic on POSIX and Windows.

    private=True: the file is created owner-only (0600) and a new parent
    directory 0700, so other OS users on the machine cannot read it (POSIX;
    on Windows the user profile's ACLs do that)."""
    if private:
        make_private_dirs(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    if private:
        tighten_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    if private:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, 0o600)
    else:
        # A fresh temp file (a planted link at <file>.tmp is removed, not written through);
        # the mode follows the umask, as for any file the user asks kx to write.
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
    os.replace(tmp, path)
