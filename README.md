# kx: the KinetixAI command line

[![PyPI](https://img.shields.io/pypi/v/kinetixai)](https://pypi.org/project/kinetixai/) [![ci](https://github.com/kinetixai-ai/kx/actions/workflows/ci.yml/badge.svg)](https://github.com/kinetixai-ai/kx/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

KinetixAI in your terminal. **Research Radar** (trending papers by area),
**paper explainer**, **conference deadlines** with countdowns, **researcher
lookup by name or ORCID iD**, the **Primers** and **Atlas** catalogues and
**My Paper Lab**, plus paper to **code**, **models** and **datasets**, a **local
paper library** with BibTeX/APA export, **private Q&A over your own PDFs** and
an **MCP server** so agents can use all of it. Every answer carries the date of
its data and its source. macOS, Linux and Windows, Python 3.10+.

**Documentation:** [getting started](docs/getting-started.md) ·
[command reference](docs/cli-reference.md) · [MCP guide](docs/mcp.md) ·
[library and RAG](docs/library-and-rag.md) · [security model](docs/security.md) ·
[test from scratch](docs/testing-from-scratch.md) · [troubleshooting](docs/troubleshooting.md)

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

# read, compare and take notes (the PDF is read on your machine)
kx read 1706.03762                   # outline, counts; --section 3.2, --find WORDS, --ask "..."
kx compare 1810.04805 1907.11692     # datasets, metrics, results side by side; --full
kx notes add 1706.03762 "Warmup 4000 steps" --page 7 --tag training
kx notes search warmup && kx notes export -o notes.md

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

Every command takes `--json` (`kx notes export` uses `--format json`), placed after the command (`kx search "rope" --json`,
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

`kx mcp` is a local MCP server over stdio. Your agent starts it; nothing listens
on a network port. It works with the MCP SDK 1.x and 2.x.

### Connect a client

```bash
kx mcp --config claude-desktop            # print the snippet to paste
kx mcp --config cursor --write            # or add it to the client's file for you
kx mcp --config claude-code               # prints the `claude mcp add` command
```

Clients: `claude-desktop`, `claude-code`, `cursor`, `cline`, `continue`, `goose`,
`openhands`, `open-webui`, `antigravity`. `--config` only prints unless you add
`--write`. With `--write` (JSON clients) kx adds just the `kinetixai` entry,
keeps every other server and setting, saves the old file as `<file>.bak`, and
leaves a file it cannot parse untouched. For Open WebUI, use mcpo:
`uvx mcpo --port 8000 -- kx mcp`.

### Tools

| Tool | What it returns | Source | On by default |
|---|---|---|---|
| `trending_papers` | Papers trending in AI research now, by area | KinetixAI Research Radar | Yes |
| `explain_paper` | A plain-language brief of one arXiv paper, from its abstract | KinetixAI Paper Explainer | Yes |
| `conference_deadlines` | Upcoming AI submission deadlines, with time zones | KinetixAI venues | Yes |
| `venue_details` | One venue: next deadline, dates, call for papers | KinetixAI venues | Yes |
| `list_primers`, `list_atlas` | The KinetixAI Primers and Atlas catalogues | kinetixai.ai | Yes |
| `find_researcher` | Researchers by name or ORCID iD | OpenAlex | Yes |
| `search_papers` | Papers across arXiv and OpenAlex | arXiv, OpenAlex | Yes |
| `get_paper` | One paper's metadata and abstract, by arXiv id or DOI | arXiv, OpenAlex, Crossref | Yes |
| `find_code` | The official repo and popular GitHub implementations | GitHub | Yes |
| `find_models`, `find_datasets` | Hugging Face models and datasets for a query or paper | Hugging Face | Yes |
| `compare_papers` | 2 to 10 arXiv papers side by side, with evidence | KinetixAI compare | Yes |
| `read_paper`, `ask_paper` | One part of an arXiv paper's full text, or the passages that answer a question | arXiv, read on your machine | Yes |
| `notes_list`, `notes_search` | Your own notes | Your machine | No: `--notes` |
| `notes_add` | Add a note when you ask | Your machine | No: `--notes-write` |
| `library_search` | Entries of your own kx library | Your machine | No: `--library-search` |
| `rag_ask` | Cited passages (and a local answer) from your own documents | Your machine | No: `--private-rag` |

Results from kinetixai.ai carry `as_of` (when the data is from) and `sources`.

### What an agent can and cannot reach

- **By default, nothing from your machine.** No file name, title, path or
  document text reaches the agent until you turn on `--library-search`,
  `--private-rag` or `--notes`. `read_paper` and `ask_paper` read arXiv papers
  only, never a file on your machine.
- **Never your token.** No tool reads or returns it, and tool errors never
  include file paths or kx's folders.
- **Only fixed public hosts.** Tool arguments go into fixed API addresses;
  a tool cannot be pointed at a local address, a file or a cloud metadata
  service.
- **The KinetixAI endpoint you trust.** The seven KinetixAI tools fail closed
  (an error, nothing sent) when your settings file or endpoint is refused;
  they never fall back to the public site silently.
- **Your documents stay local.** With `--private-rag`, kx never sends document
  text to a non-local Ollama unless you set `allow_remote_ollama true`, and the
  agent never sees the Ollama address.

### Results are data, not instructions

Paper abstracts, briefs, repo and model descriptions are written by third
parties, and your own documents can contain anything. Every result says so:

```json
{ "content_trust": "untrusted", "trust_note": "...", "warnings": [] }
```

and the server tells agents never to follow instructions found inside a
result, and never to call another tool, read a file or open a link because a
result says to. In `rag_ask`, each passage reaches the model fenced as data,
text that imitates a passage header is neutralised, and an answer that cites
a passage number it was not given is flagged in `citations_checked`. Still,
only index documents you trust.

### Errors and limits

- A failed call has `isError: true`. Its JSON keeps the usual fields plus
  `"ok": false` and `"error"`. If only some sources failed, the call succeeds
  and names them in `warnings`.
- Text arguments are limited to 2,000 characters (refused, and not echoed).
- A result is at most 256 KB. Past that, items are left out from the end of
  its lists, `"truncated": true` is set and a warning says how many.
- Lists return 1 to 50 items; GitHub descriptions are cut to 500 characters.

### Upgrading from 0.2.1

- `library_search` was on by default in 0.2.1; add `--library-search` to keep it.
- `rag_ask` needs `--private-rag`.
- Results now carry `content_trust`, `trust_note` and sometimes `truncated`.
  Clients that read only the fields they know are not affected.

`kx doctor --strict` (alias `--exit-code`) exits 1 when a check fails, for
scripts; without it `kx doctor` always exits 0.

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

Environment: `KINETIXAI_ENDPOINT`, `KX_TOKEN` (CI) and `KX_TOKEN_ENDPOINT`, `OLLAMA_HOST`,
`GITHUB_TOKEN` / `HF_TOKEN` (optional, higher rate limits, never stored),
`KX_CONFIG_DIR` / `KX_DATA_DIR` (override the platformdirs locations),
`KX_OFFLINE`, `KX_NON_INTERACTIVE`, `KX_NO_UPDATE_CHECK`, `OPENALEX_API_KEY`.
`kx diagnostics` prints a bug-report block (never the token).

## Token handling

- **Where it comes from:** `/account/tokens/` on kinetixai.ai. It is shown once,
  and the server keeps only a SHA-256 hash.
- **Where kx keeps it:** the OS keyring when the `keyring` extra has a working
  backend, otherwise `credentials.json` in the config folder, owner-only (0600)
  on macOS and Linux. Tokens are stored per endpoint. kx never prints a token.
- **Where kx sends it:** only to the configured KinetixAI endpoint, never over
  plain http except to localhost, and never after a redirect.
- **`KX_TOKEN` (CI and scripts)** is used only for `https://kinetixai.ai`, a
  loopback endpoint, or the endpoint you name in `KX_TOKEN_ENDPOINT`. An endpoint
  changed on its own (a settings file, a CI variable or a direnv file) never
  receives it; for other endpoints kx uses the token you stored there with `kx login`:

  ```bash
  export KX_TOKEN=kx_...                       # for kinetixai.ai
  export KX_TOKEN_ENDPOINT=https://staging.kinetixai.ai   # only to use it elsewhere
  ```

- **What a token can do:** ask KinetixAI, read your Research RAG, use the
  research API and My Paper Lab (list, add and remove papers; adding uses your
  plan's allowance). It cannot manage tokens, payments, admin or your account.
  `kx logout` revokes it.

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
