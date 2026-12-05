# kx: the KinetixAI command line

[![PyPI](https://img.shields.io/pypi/v/kinetixai)](https://pypi.org/project/kinetixai/) [![ci](https://github.com/kinetixai-ai/kx/actions/workflows/ci.yml/badge.svg)](https://github.com/kinetixai-ai/kx/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

KinetixAI in your terminal. **Research Radar** (trending papers by area),
**paper explainer**, **conference deadlines** with countdowns, **researcher
lookup by name or ORCID iD**, the **Primers** and **Atlas** catalogues and
**My Paper Lab**, plus paper to **code**, **models** and **datasets**, a **local
paper library** with BibTeX/APA export, **private Q&A over your own PDFs** and
an **MCP server** so agents can use all of it. Every answer carries the date of
its data and its source. macOS, Linux and Windows, Python 3.10+.

## Install

| Where | Command |
|---|---|
| macOS / Linux | `curl -fsSL https://kinetixai.ai/install.sh \| sh` |
| Windows (PowerShell) | `irm https://kinetixai.ai/install.ps1 \| iex` |
| Any OS, PyPI | `pipx install "kinetixai[rag,mcp]"` |
| From source | `pipx install "git+https://github.com/kinetixai-ai/kx.git"` |
| No Python | standalone binaries on [GitHub Releases](https://github.com/kinetixai-ai/kx/releases/latest): `kx-linux-x86_64`, `kx-macos-arm64`, `kx-windows-x86_64.exe` (check them against `SHA256SUMS`) |

kx is on PyPI as [`kinetixai`](https://pypi.org/project/kinetixai/). The
installers never use sudo/Administrator, check for Python 3.10+, verify the
SHA-256 of the wheel they download, keep it in `~/.kinetixai/wheels` (so
`pipx reinstall` / `pipx upgrade` keep working), and use pipx if present
(otherwise a venv in `~/.kinetixai`). By default they install the release
wheel published on kinetixai.ai; set `KX_SOURCE=pypi` to install from PyPI or
`KX_SOURCE=git` to install from this repository. Options: `KX_EXTRAS` (default
`rag,mcp`), `KX_SOURCE=site|pypi|git`, `KX_WHEEL=<local wheel>`, `KX_NO_PIPX=1`,
and on Windows `KX_NO_MODIFY_PATH=1`.

Extras: `rag` (pypdf, to read PDFs), `mcp` (the agent server), `keyring` (token
in the OS keychain), `all`. Add one later with `pipx inject kinetixai pypdf`.

Then run `kx doctor`.

## Use

```bash
# KinetixAI, dated and sourced
kx radar                             # trending papers; --area agentic-ai, --areas, --open 3
kx status                            # how current the radar and deadlines are, as the site reports it
kx explain 1706.03762                # plain-language brief; --for engineer
kx venues deadlines --within 60      # next submission deadlines, AoE, with countdowns
kx venues show neurips
kx authors find 0000-0002-1825-0097  # by ORCID iD or name, via OpenAlex
kx authors works "Tri Dao"
kx primers list && kx atlas list --track foundations
kx lab list                          # My Paper Lab (needs kx login)
kx open venues                       # the matching kinetixai.ai page

# papers (arXiv + OpenAlex; add --source semantic to include Semantic Scholar)
kx search "speculative decoding" -n 5
kx get 1706.03762                    # metadata + abstract; --pdf to download, --bibtex
kx cite 1706.03762 --format apa
kx scholar "Tri Dao"

# paper -> code, models, datasets (GitHub + Hugging Face public APIs)
kx code 2205.14135                   # official repo first, then GitHub by stars
kx models 2307.09288                 # models that cite the paper
kx models whisper --task automatic-speech-recognition --sort likes
kx datasets "code generation"

# local library (JSON in your data dir; works offline)
kx library add 2205.14135 2106.09685 --pdf --tag attention
kx library add ~/Downloads/notes.pdf
kx library list
kx library export -o refs.bib        # or --format apa | json

# private RAG over the library (+ any folder)
kx rag index --path ~/papers
kx rag ask "How does FlashAttention reduce HBM traffic?"

# agents (MCP over stdio)
kx mcp --config goose                # also: claude-desktop, cline, continue, openhands, open-webui, cursor, antigravity
kx mcp                               # run the server

# account (for kx ask and kx lab)
kx login                             # paste a token from https://kinetixai.ai/account/tokens/
kx whoami
kx ask "What is RLVR?"
kx logout                            # revokes the token and forgets it
```

Every command takes `--json`, placed after the command (`kx search "rope" --json`,
not `kx --json search`): ASCII-safe JSON on stdout, errors on stderr.

KinetixAI data comes from versioned feeds on kinetixai.ai, kept on your machine
for 10 minutes and revalidated after that. When the site has a newer verified
update of the Research Radar or the deadlines, kx uses it, and shows the
refresh status the site reports (up to date, update delayed, last verified
update). If the site cannot be reached, kx
uses the saved copy and says so; `--offline` (or `KX_OFFLINE=1`) never touches
the network. `kx cache info` shows what is saved and how old it is.

Exit codes: `0` ok, `1` error, `2` bad usage, `3` sign-in needed, `4` plan or
rate limit, `5` network or service unavailable, `6` not found.

## Local RAG and privacy

`kx rag index` chunks your library (titles, abstracts and PDF text) and any
`--path` folders (PDF, Markdown, text), and stores the index in your data
directory. Retrieval is BM25 in pure Python. If Ollama is running at
`localhost:11434` with `nomic-embed-text` pulled, kx adds embeddings (hybrid
retrieval, cached between runs); `kx rag ask` then answers with your Ollama
model (`kx config set ollama_model qwen2.5`) and cites passages as `[n]`.
Without Ollama you get the best passages with sources. With a local Ollama,
nothing leaves the machine; if `ollama_url`/`OLLAMA_HOST` points elsewhere, kx
says so on every answer. For agents (`kx mcp --private-rag`) kx never sends
your documents' text to a non-local Ollama unless you allow it with
`kx config set allow_remote_ollama true`; the agent never sees the Ollama URL.
Requests to a local Ollama never use your HTTP proxy settings; a remote one
you allowed does. Passwords in URLs are masked whenever kx prints a setting.

## MCP tools

`trending_papers`, `explain_paper`, `conference_deadlines`, `venue_details`,
`find_researcher`, `list_primers`, `list_atlas`, `search_papers`, `get_paper`,
`find_code`, `find_models`, `find_datasets` (public sources only; results from
kinetixai.ai include their `as_of` date and sources). Two tools that read your
own files are off unless you turn each on: `library_search` with
`kx mcp --library-search`, `rag_ask` with `kx mcp --private-rag`; neither flag
turns on the other. Without them no file name, title, author, abstract, path or
document text from your machine reaches the agent. Works with MCP SDK 1.x and 2.x. For Open WebUI,
expose it through mcpo: `uvx mcpo --port 8000 -- kx mcp`.

`kx mcp --config <client>` only prints a snippet; it never edits your files.

Next release (0.2.2, unreleased; not in 0.2.1 on PyPI):

- **`rag_ask` is off unless you opt in.** Its answers carry passages from your
  own indexed documents (your library's PDFs and any `--path` folder) to the
  agent, and so to whatever model the agent uses, which may be a cloud model.
  Your library entries are indexed too, so with `--private-rag` alone its
  answers can include their titles, abstracts and PDF file names (but not
  `library_search`, which needs `--library-search`).
  Start the server with `kx mcp --private-rag` to allow it, or generate a
  config that does: `kx mcp --config <client> --private-rag [--write]`.
  Without the flag `rag_ask` is not offered to the agent at all (not in
  `tools/list`; calling it is an unknown-tool error). With the flag it answers
  only from the index in your own kx data directory (refused if another OS
  user owns it), only with passages from your library or from files that
  still resolve inside a folder you indexed (links that point outside are not
  indexed), and it shows paths relative to that folder, not absolute ones.
  The index and library files are written owner-only (0600).
  On Linux and macOS kx refuses an index or library file that another OS user
  owns, that others can change, or that is a symbolic link, and never reuses
  such an index's folders or embeddings when you rebuild; files you own that
  the group or others can read or write are tightened to 0600. A symbolic-link
  `library.json` (stow, chezmoi) and drives that show every file as writable
  by everyone (CIFS/SMB, WSL drvfs) are refused with a message saying what to
  do; keep `KX_DATA_DIR` on a local disk. kx tightens only its own folders
  (the platform defaults and their `rag`/`pdfs` subfolders): a `KX_DATA_DIR`
  or `KX_CONFIG_DIR` you chose is left as it is, with a one-line notice. kx
  prints a notice whenever it tightens a file or folder. `kx rag index` lists the cached
  embeddings it reuses (`--forget-all-paths` starts clean) and the folders it
  keeps from the previous index. Limits: 50,000 passages, 256 MiB index. **Windows:** there is no owner
  check and symbolic links are followed; the boundary is your user profile's
  permissions, so do not point `KX_DATA_DIR` or `KX_CONFIG_DIR` at a shared
  folder there.
  **Prompt injection:** with `--private-rag` on, the agent reads text from your
  documents. A document can contain instructions aimed at the agent; results
  (and any Ollama answer written from them, and `library_search` entries) are
  marked untrusted, but only index documents you trust.
  Tool error messages do not include file paths or kx's directories.
- **`library_search` is off unless you opt in** (`kx mcp --library-search`, or
  `kx mcp --config <client> --library-search [--write]`). With it on, it
  returns your library entries (title, authors, abstract, tags and the PDF's
  file name, never its path), marked as untrusted content.
  **Upgrading from 0.2.1:** `library_search` was on by default there; add
  `--library-search` to the server's args if you want to keep it.
- **Failures are MCP tool errors.** When every source a tool asked failed
  (network, proxy, provider down) or an argument is invalid, the result has
  `isError: true`. The first text block is the same JSON as before, now with
  `"ok": false` and `"error"`; `structuredContent` holds the same object; a
  second text block says what failed. If only some sources failed, the call
  succeeds and lists the failures in `warnings`. Unknown tools and malformed
  requests are handled by the MCP SDK.
- `kx mcp --config antigravity` for Antigravity
  (`~/.gemini/config/mcp_config.json`, or `<workspace>/.agents/mcp_config.json`).
- `kx mcp --config claude-code` prints the `claude mcp add` command.
- `kx mcp --config <client> --write [--file PATH]` for the JSON clients
  (antigravity, cursor, claude-desktop, cline with `--file`): adds only the
  `kinetixai` entry under `mcpServers`, keeps every other server and setting,
  saves the previous file as `<file>.bak`, and leaves a file it cannot parse
  untouched.
- `kx doctor --strict` (alias `--exit-code`) exits 1 when a check fails
  (Python version, an unreadable library file, a network probe). Without it
  `kx doctor` still always exits 0.

## Configure

```bash
kx config show
kx config set endpoint https://kinetixai.ai
kx config set ollama_model llama3.1
kx config set embed_model nomic-embed-text
kx config set token_store file       # skip the OS keyring
kx config set allow_remote_ollama true   # let agent requests use a non-local Ollama (off by default)
kx config set update_check off       # no daily new-version notice
```

`config.json` follows the same trust rules as the library: written 0600, and
ignored (defaults used, with a warning) if another OS user owns it, every user
can write it, or it is a symbolic link.

Environment: `KINETIXAI_ENDPOINT`, `KX_TOKEN` (CI), `OLLAMA_HOST`,
`GITHUB_TOKEN` / `HF_TOKEN` (optional, higher rate limits, never stored),
`KX_CONFIG_DIR` / `KX_DATA_DIR` (override the platformdirs locations),
`KX_OFFLINE`, `KX_NON_INTERACTIVE`, `KX_NO_UPDATE_CHECK`, `OPENALEX_API_KEY`.
`kx diagnostics` prints a bug-report block (never the token).

## Token handling

Tokens come from `/account/tokens/`, are shown once, and the server keeps only
a SHA-256 hash. kx stores the token per endpoint in the OS keyring when the
`keyring` extra has a working backend, otherwise in `credentials.json` in the
config dir, created owner-only (0600) on macOS/Linux. kx never prints it,
refuses to send it over plain http except to localhost, and only sends it to
the configured KinetixAI endpoint. A token can call `/api/auth/me`, `/api/ask`,
`/api/rag/*`, `/api/research/*` and My Paper Lab; it cannot manage tokens, payments or the
account.

## Develop

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                      # offline; every HTTP source is mocked
```

Standalone binary: `pip install ".[rag,mcp,build]"` then
`pyinstaller --onefile --name kx --collect-submodules kinetixai --collect-all mcp --copy-metadata mcp packaging/kx_entry.py`.
`python packaging/mcp_smoke.py dist/kx mcp` does a real MCP handshake against it.

## Contributing and support

Bugs and ideas: [open an issue](https://github.com/kinetixai-ai/kx/issues).
Pull requests are welcome; please run `pytest -q` first. Security problems:
see [SECURITY.md](SECURITY.md), not public issues.

## Releasing

Bump the version in `pyproject.toml` and `src/kinetixai/__init__.py`, merge,
then `git tag vX.Y.Z && git push origin vX.Y.Z`. The release workflow
publishes to PyPI (trusted publishing, no stored token), builds binaries for
Linux, macOS and Windows and attaches them with `SHA256SUMS` to the GitHub
release.

To repair the files on an existing release (for example when the wheel or
sdist attached to it are not the bytes on PyPI): Actions > release > Run
workflow, use the workflow from `main`, and enter the existing tag (e.g.
`v0.2.1`). It does not publish to PyPI again; it downloads that version's
wheel and sdist from PyPI (SHA-256 checked), rebuilds the binaries from the
tag, replaces the release files and `SHA256SUMS`, and fails if the attached
wheel or sdist differ from PyPI. Check afterwards with
`gh api repos/kinetixai-ai/kx/releases/tags/<tag>` (asset `digest`) against
`https://pypi.org/pypi/kinetixai/<version>/json`.

## License

MIT. Copyright (c) 2026 Rohit S Patel / Narmadya Innovations.
