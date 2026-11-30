"""Where kx may read and write local files, and how much.

`kx convert`, `kx primers build` and the MCP tools build_primer and
convert_document read a source file and write a bundle of outputs. Before
0.3.0 they would read any path and write to any folder they were given,
which is harmless when you type the path yourself and is not when an agent
does (an MCP client can be steered by the documents it reads).

A PathPolicy names the authorized directories:

  * CLI: the current directory, plus `allowed_dirs` (config) and
    KX_ALLOWED_DIRS. A configured `primer_copy_to` folder is also an output.
  * MCP: nothing, unless the server was started with --allow-dir (or
    KX_ALLOWED_DIRS / `allowed_dirs`). Outputs go under one output root
    (--output-dir, KX_OUTPUT_DIR or `mcp_output_dir`; default: the first
    allowed directory). MCP paths must be relative.

Every path is checked the same way:

  * rejected outright: "..", "~", NUL bytes, Windows drive (C:...) and UNC
    (\\\\server\\share) paths, and absolute paths where the policy is relative-only;
  * the authorized roots are resolved with realpath once;
  * the path must sit lexically inside a root, and no component below the root
    may be a symlink: on POSIX the file is opened one component at a time with
    O_NOFOLLOW relative to the previous directory's descriptor (openat), so a
    symlink swapped in after the check is refused, not followed;
  * the file is read from that same descriptor (size checked with fstat), so
    what was checked is what is read.
"""
from __future__ import annotations

import errno
import io
import os
import re
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

MiB = 1024 * 1024


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return default


@dataclass(frozen=True)
class Limits:
    """Resource limits. Every one can be raised with an environment variable."""
    max_input_bytes: int = 25 * MiB        # KX_MAX_INPUT_BYTES: a source file
    max_pdf_pages: int = 60                # KX_MAX_PDF_PAGES: pages read from a PDF
    max_slides: int = 300                  # KX_MAX_SLIDES: slides read from a .pptx
    max_output_bytes: int = 200 * MiB      # KX_MAX_OUTPUT_BYTES: all files one build writes
    max_download_bytes: int = 100 * MiB    # KX_MAX_DOWNLOAD_BYTES: one remote file
    max_redirects: int = 5
    build_timeout_s: int = 0               # KX_BUILD_TIMEOUT: 0 = none (CLI); MCP sets one

    @classmethod
    def from_env(cls, **overrides) -> "Limits":
        base = cls(**overrides)
        return cls(
            max_input_bytes=_env_int("KX_MAX_INPUT_BYTES", base.max_input_bytes),
            max_pdf_pages=_env_int("KX_MAX_PDF_PAGES", base.max_pdf_pages),
            max_slides=_env_int("KX_MAX_SLIDES", base.max_slides),
            max_output_bytes=_env_int("KX_MAX_OUTPUT_BYTES", base.max_output_bytes),
            max_download_bytes=_env_int("KX_MAX_DOWNLOAD_BYTES", base.max_download_bytes),
            max_redirects=base.max_redirects,
            build_timeout_s=_env_int("KX_BUILD_TIMEOUT", base.build_timeout_s),
        )


MCP_BUILD_TIMEOUT_S = 1800


class PathPolicyError(PermissionError):
    """A path outside the authorized directories, or one kx will not follow."""


class LimitError(ValueError):
    """A file or a build over one of the resource limits."""


_DRIVE = re.compile(r"^[A-Za-z]:")
_HAS_OPENAT = (hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd
               and hasattr(os, "O_DIRECTORY"))


def _split_env(value: str | None) -> list[str]:
    return [p for p in (value or "").split(os.pathsep) if p.strip()]


def _real(p: str | Path) -> Path:
    return Path(os.path.realpath(os.path.abspath(os.path.expanduser(str(p)))))


def check_syntax(raw: str, *, allow_absolute: bool) -> str:
    """Reject path shapes kx never accepts. Returns the path with / separators."""
    if not isinstance(raw, str) or not raw.strip():
        raise PathPolicyError("path must not be empty.")
    if "\x00" in raw:
        raise PathPolicyError("path contains a NUL byte.")
    s = raw.strip()
    if s.startswith("~"):
        raise PathPolicyError(f"{raw!r}: '~' paths are not accepted; give the path inside an "
                              "authorized directory.")
    if s.startswith(("\\\\", "//")) or s.startswith("\\??\\"):
        raise PathPolicyError(f"{raw!r}: UNC and network paths are not accepted.")
    is_windows_abs = bool(_DRIVE.match(s))
    if is_windows_abs and sys.platform != "win32":
        raise PathPolicyError(f"{raw!r}: Windows drive paths are not accepted here.")
    parts = re.split(r"[\\/]+", s)
    if any(p == ".." for p in parts):
        raise PathPolicyError(f"{raw!r}: '..' is not allowed in a path.")
    absolute = (s.startswith(("/", "\\")) or is_windows_abs
                or PureWindowsPath(s).is_absolute() or PurePosixPath(s).is_absolute())
    if absolute and not allow_absolute:
        raise PathPolicyError(f"{raw!r}: absolute paths are not accepted; give a path relative to "
                              "an authorized directory.")
    return s


def _inside(child: Path, root: Path) -> bool:
    try:
        child.relative_to(root)
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class PathPolicy:
    input_roots: tuple[Path, ...] = ()
    output_roots: tuple[Path, ...] = ()
    output_base: Path | None = None        # where relative output paths land
    allow_absolute: bool = True
    base: Path | None = None               # where relative input paths are tried first (CLI: cwd)
    limits: Limits = field(default_factory=Limits)
    label: str = "kx"

    # ── constructors ────────────────────────────────────────────────────

    @classmethod
    def cli(cls, extra_outputs: list[str | Path] | None = None) -> "PathPolicy":
        """CLI: cwd plus allowed_dirs (config) and KX_ALLOWED_DIRS."""
        from . import config
        cwd = _real(os.getcwd())
        dirs = [cwd] + [_real(d) for d in configured_dirs(config)]
        outs = list(dirs)
        copy_to = (config.get("primer_copy_to", "") or "").strip()
        if copy_to:
            outs.append(_real(copy_to))
        outs += [_real(p) for p in (extra_outputs or [])]
        return cls(input_roots=_dedupe(dirs), output_roots=_dedupe(outs), output_base=cwd,
                   allow_absolute=True, base=cwd, limits=Limits.from_env(), label="kx")

    @classmethod
    def mcp(cls, allow_dirs: list[str] | None = None, output_dir: str | None = None) -> "PathPolicy":
        """MCP: only what the user authorized; relative paths only."""
        from . import config
        dirs = [_real(d) for d in (list(allow_dirs or []) + configured_dirs(config))]
        out_raw = (output_dir or os.environ.get("KX_OUTPUT_DIR")
                   or config.get("mcp_output_dir", "") or "")
        out = _real(out_raw) if out_raw.strip() else (dirs[0] if dirs else None)
        return cls(input_roots=_dedupe(dirs), output_roots=(out,) if out else (),
                   output_base=out, allow_absolute=False, base=None,
                   limits=Limits.from_env(build_timeout_s=MCP_BUILD_TIMEOUT_S), label="kx mcp")

    # ── inputs ──────────────────────────────────────────────────────────

    def _how(self) -> str:
        if self.label == "kx mcp":
            return ("start the server with --allow-dir DIR (or set KX_ALLOWED_DIRS, or "
                    "`kx config set allowed_dirs DIR`)")
        return ("run kx from that folder, or authorize it with `kx config set allowed_dirs DIR` "
                "or KX_ALLOWED_DIRS")

    def _candidates(self, s: str) -> list[tuple[Path, list[str]]]:
        """(root, parts below root) for every root the path could live in."""
        out: list[tuple[Path, list[str]]] = []
        p = Path(s)
        if p.is_absolute():
            found = _locate_absolute(Path(os.path.abspath(s)), self.input_roots, keep_last=True)
            return [found] if found else []
        parts = [x for x in re.split(r"[\\/]+", s) if x not in ("", ".")]
        bases = ([self.base] if self.base else []) + list(self.input_roots)
        for b in bases:
            b_real = _real(b)
            root = next((r for r in self.input_roots if _inside(b_real, r)), None)
            if root is None:
                continue
            out.append((root, list(b_real.relative_to(root).parts) + parts))
        return out

    def is_local_candidate(self, raw: str) -> bool:
        """Does this look like a local file path (vs an id or URL)?"""
        s = (raw or "").strip()
        if re.match(r"^[a-z][a-z0-9+.-]*://", s, re.I):
            return False
        if s.startswith(("~", "/", "\\", "./", ".\\")) or _DRIVE.match(s) or ".." in s:
            return True
        return bool(re.search(r"\.(pptx|pdf|md|markdown|txt)$", s, re.I))

    def read_input(self, raw: str) -> tuple[Path, bytes]:
        """Read a source file inside an authorized directory. Returns (path, bytes)."""
        s = check_syntax(raw, allow_absolute=self.allow_absolute)
        if not self.input_roots:
            raise PathPolicyError(f"reading local files is off: no authorized directories. To allow it, "
                                  f"{self._how()}.")
        cands = self._candidates(s)
        if not cands:
            raise PathPolicyError(f"{raw!r} is outside the authorized directories "
                                  f"({', '.join(map(str, self.input_roots))}). To allow it, {self._how()}.")
        last: Exception | None = None
        for root, parts in cands:
            if not parts:
                last = PathPolicyError(f"{raw!r} is a directory, not a file.")
                continue
            try:
                return root.joinpath(*parts), _read_beneath(root, parts, self.limits.max_input_bytes)
            except FileNotFoundError as exc:
                last = exc
        if isinstance(last, FileNotFoundError):
            raise FileNotFoundError(f"{raw!r}: no such file in the authorized directories.")
        raise last or PathPolicyError(f"{raw!r} could not be read.")

    # ── outputs ─────────────────────────────────────────────────────────

    def output_dir(self, raw: str | Path, *, create: bool = True) -> Path:
        """An output folder inside an authorized output root, created without
        following symlinks. Returns its real path."""
        s = check_syntax(str(raw), allow_absolute=self.allow_absolute)
        if not self.output_roots:
            raise PathPolicyError(f"writing files is off: no authorized output directory. To allow it, "
                                  f"{self._how()} (or set --output-dir).")
        p = Path(s)
        if p.is_absolute():
            found = _locate_absolute(Path(os.path.abspath(s)), self.output_roots, keep_last=False)
        else:
            base = _real(self.output_base) if self.output_base else None
            root = next((r for r in self.output_roots if base and _inside(base, r)), None)
            found = ((root, list(base.relative_to(root).parts)
                      + [x for x in re.split(r"[\\/]+", s) if x not in ("", ".")])
                     if root else None)
        if not found:
            raise PathPolicyError(f"output folder {str(raw)!r} is outside the authorized output "
                                  f"directories ({', '.join(map(str, self.output_roots))}). "
                                  f"To allow it, {self._how()}.")
        root, parts = found
        cur = root
        for part in parts:
            cur = cur / part
            try:
                st = os.lstat(cur)
            except (FileNotFoundError, NotADirectoryError):
                if not create:
                    continue
                os.mkdir(cur)
                st = os.lstat(cur)
            if stat.S_ISLNK(st.st_mode) or _is_junction(cur):
                raise PathPolicyError(f"output folder {str(raw)!r}: {cur} is a symlink; kx does not "
                                      "write through symlinks.")
            if create and not stat.S_ISDIR(st.st_mode):
                raise PathPolicyError(f"output folder {str(raw)!r}: {cur} is not a folder.")
        if create and not _inside(_real(cur), root):
            raise PathPolicyError(f"output folder {str(raw)!r} resolves outside {root}.")
        return cur


def _locate_absolute(lexical: Path, roots: tuple[Path, ...],
                     keep_last: bool) -> tuple[Path, list[str]] | None:
    """(root, real parts below it) for an absolute path, or None.

    The path's existing ancestors are resolved with realpath (so
    /var -> /private/var on macOS and 8.3 short names on Windows still match
    their root), and the result must lie inside a root. Nothing below that
    point is resolved: for an input the final component is never followed,
    and the parts returned are then opened one by one without following
    symlinks."""
    anc, rest = (lexical.parent, [lexical.name]) if keep_last else (lexical, [])
    while not os.path.lexists(anc) and anc.parent != anc:
        rest.insert(0, anc.name)
        anc = anc.parent
    full = _real(anc).joinpath(*rest)
    for root in roots:
        if _inside(full, root):
            return root, list(full.relative_to(root).parts)
    return None


def configured_dirs(config_mod) -> list[str]:
    dirs = _split_env(os.environ.get("KX_ALLOWED_DIRS"))
    dirs += _split_env(config_mod.get("allowed_dirs", "") or "")
    return dirs


def _dedupe(paths: list[Path]) -> tuple[Path, ...]:
    seen: list[Path] = []
    for p in paths:
        if p not in seen:
            seen.append(p)
    return tuple(seen)


def _is_junction(p: Path) -> bool:
    fn = getattr(os.path, "isjunction", None)  # Python 3.12+
    try:
        return bool(fn and fn(p))
    except OSError:
        return False


def _check_size(st: os.stat_result, limit: int, name: str) -> None:
    if not stat.S_ISREG(st.st_mode):
        raise PathPolicyError(f"{name} is not a regular file.")
    if st.st_size > limit:
        raise LimitError(f"{name} is {st.st_size / MiB:.1f} MiB, over the {limit / MiB:.0f} MiB input "
                         "limit (raise it with KX_MAX_INPUT_BYTES).")


def _read_fd(fd: int, limit: int, name: str) -> bytes:
    st = os.fstat(fd)
    _check_size(st, limit, name)
    buf = io.BytesIO()
    while True:
        chunk = os.read(fd, 1 << 20)
        if not chunk:
            break
        buf.write(chunk)
        if buf.tell() > limit:
            raise LimitError(f"{name} grew past the {limit / MiB:.0f} MiB input limit while reading.")
    return buf.getvalue()


def _read_beneath(root: Path, parts: list[str], limit: int) -> bytes:
    name = "/".join(parts)
    if _HAS_OPENAT:
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        file_flags = (os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
                      | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOCTTY", 0))
        fd = os.open(str(root), os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0))
        try:
            for part in parts[:-1]:
                try:
                    nfd = os.open(part, dir_flags, dir_fd=fd)
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise PathPolicyError(f"{name}: '{part}' is a symlink or not a folder; "
                                              "kx does not follow symlinks.")
                    raise
                os.close(fd)
                fd = nfd
            try:
                ffd = os.open(parts[-1], file_flags, dir_fd=fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:      # the file itself is a symlink
                    raise PathPolicyError(f"{name} is a symlink; kx does not follow symlinks.")
                raise
            try:
                return _read_fd(ffd, limit, name)
            finally:
                os.close(ffd)
        finally:
            os.close(fd)
    # Windows: no openat. Check every component with lstat, then confirm the
    # opened file is the one that was checked.
    cur = root
    for part in parts:
        cur = cur / part
        st = os.lstat(cur)
        if stat.S_ISLNK(st.st_mode) or _is_junction(cur):
            raise PathPolicyError(f"{name}: '{part}' is a symlink; kx does not follow symlinks.")
    if not _inside(_real(cur), root):
        raise PathPolicyError(f"{name} resolves outside {root}.")
    checked = os.lstat(cur)
    fd = os.open(str(cur), os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) != (checked.st_dev, checked.st_ino):
            raise PathPolicyError(f"{name} changed while it was being opened.")
        return _read_fd(fd, limit, name)
    finally:
        os.close(fd)


def guard_target(path: Path) -> Path:
    """Before writing a file: refuse to write through an existing symlink."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return path
    if stat.S_ISLNK(st.st_mode) or _is_junction(path):
        raise PathPolicyError(f"{path} is a symlink; kx does not write through symlinks.")
    if not stat.S_ISREG(st.st_mode) and not stat.S_ISDIR(st.st_mode):
        raise PathPolicyError(f"{path} is not a regular file.")
    return path


def output_bytes(paths: list[Path]) -> int:
    total = 0
    for p in paths:
        try:
            total += os.lstat(p).st_size
        except OSError:
            pass
    return total
