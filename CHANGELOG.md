# Changelog

## 0.3.0 (unreleased)
- Security: local file access and remote fetching are now confined.
  - `convert_document` could read any file the user can read, and
    `build_primer` / `convert_document` could write to any folder. Over MCP
    both are now OFF by default and not listed in `tools/list`; turn them on
    with `kx mcp --allow-file-tools --allow-dir <folder>` (or
    `KX_MCP_FILE_TOOLS=1` / `kx config set mcp_file_tools on`, with
    `KX_ALLOWED_DIRS` / `kx config set allowed_dirs`). Their paths must be
    relative to an authorized folder; outputs go under `--output-dir`
    (default: the first `--allow-dir`). `out_dir` defaults are now `primers`
    and `convert`, relative to that folder.
  - **Behaviour change (CLI):** `kx convert`, `kx primers build`,
    `kx primers compare` and `kx primers autobuild` read sources and write
    outputs only inside the current directory and `allowed_dirs` /
    `KX_ALLOWED_DIRS`. A `--copy-to` you type and `primer_copy_to` remain
    allowed as outputs.
  - `..`, `~`, NUL bytes, Windows drive and UNC paths are rejected (absolute
    paths too, over MCP). Roots are resolved with realpath; files are opened
    one component at a time with `O_NOFOLLOW` (openat) on POSIX, so a symlink
    below an authorized folder is refused, including one swapped in after
    the check. Outputs are never written through an existing symlink.
  - PDF downloads (`kx get --pdf`, `kx library add --pdf`) take their link from
    third-party metadata; they are now https only (http is upgraded), refuse
    private, loopback, link-local, CGNAT and cloud metadata addresses on every
    redirect (at most 5), and check the content type, the `%PDF-` header and
    a size cap. GitHub sources must be https and cannot be redirected off
    GitHub's hosts; other URLs are not fetched as sources.
  - WeasyPrint and Playwright no longer load any file or network resource
    while rendering a primer.
  - Limits with clear errors: source file size (`KX_MAX_INPUT_BYTES`, 25 MiB),
    PDF pages read (`KX_MAX_PDF_PAGES`, 60, with a warning), slides
    (`KX_MAX_SLIDES`, 300), total output (`KX_MAX_OUTPUT_BYTES`, 200 MiB),
    downloads (`KX_MAX_DOWNLOAD_BYTES`, 100 MiB), MCP build time
    (`KX_BUILD_TIMEOUT`, 1800 s over MCP) and MCP page/export counts. Over MCP
    every refusal is a tool error (`isError: true`).
  - `primers_catalog.yaml` and the docs no longer carry a personal absolute
    `copy_to` path; set your own with `kx config set primer_copy_to`.
- Includes everything in 0.2.2 below. `kx mcp serve`, `kx mcp install` and
  `kx mcp info` take `--private-rag`; `install` also takes `--write [--file]`
  (JSON clients with `mcpServers`: claude-desktop, cursor, antigravity,
  gemini-cli; cline with `--file`). Generated configs run `kx mcp serve` and
  name the server `kinetixai` in every client, including the Claude Code
  command. `build_primer` and `convert_document` failures are MCP tool errors
  (`isError: true`) like the research tools.
- `kx primers compare --topic X --models a,b,c` builds the same one-page
  sample with each candidate and prints time, sections, words and whether each
  met the density quota, so a model is chosen on evidence rather than after an
  eight-page run. With no `--models` it compares every chat model the local
  engine serves.
- Builds now report how long each page took and roughly how much is left.
- Output dependencies are checked before the first model call, not after the
  last one: a missing renderer used to surface only after a full run of local
  inference, throwing the written pages away. If rendering fails anyway, the
  pages are saved as `<slug>.primer.json` so the run can be rendered rather
  than repeated.
- The Ollama engine asked for `llama3.1` whether or not it was ever pulled.
  kx now asks the server which models it has, skips embedding models that
  cannot chat, honours a configured name only when the server really has it
  (matching `llama3.1` to an installed `llama3.1:8b`), and names the model it
  chose so a run can be repeated.
- Auto engine selection probed a port and accepted any answer under HTTP 500,
  so a plain web server on 8080 could be chosen as an inference server. The
  probe now requires a real model list, and the chosen engine is reported with
  the model it is serving.
- A local server (llama.cpp, LM Studio, Jan, LocalAI) serves whatever is
  loaded, so kx asks it for the model name instead of refusing without
  `--model`.
- When every page fails, the per-page reasons are reported. They were being
  collected and then thrown away behind a generic message.
- `kx doctor` now reports which build is actually running (interpreter and
  package path), lists the commands that build exposes, and checks the
  `primers` extra. A stale install on PATH used to look identical to a current
  one until a command came back "No such command".
- `--copy-to` (and `kx config set primer_copy_to`) copies finished primers to a
  second folder — a notes directory, a shared drive, a repo. A destination that
  cannot be written is a warning, never a lost build.
- `kx config set primer_engine` now rejects an unknown engine and lists the
  valid ones instead of accepting it and failing later.
- Citation filtering matched ambiguous markers as substrings, so "iter" (for
  ITER, the fusion reactor) matched "iterative" and dropped real CUDA papers.
  Markers are whole-word now, and a paper that matches the topic strongly
  survives one stray marker.
- Full Primers reference in docs/PRIMERS.md.
- 22 engines, from one registry: self-hosted and open source (Ollama, vLLM,
  llama.cpp, LM Studio, Jan, LocalAI, TGI, text-generation-webui, llamafile),
  hosted (Claude, OpenAI, Gemini, Groq, OpenRouter, Together, DeepSeek,
  Mistral, Fireworks, Cerebras, xAI), plus `mcp` and `outline`. Endpoints move
  with `--api-base` or a `*_BASE_URL` variable.
- `--engine` is now optional: kx prefers a local server that is running, then
  a provider whose key is set, and reports what it chose. `kx primers engines`
  lists them all with their status. `kx config set primer_engine/primer_model`
  makes the choice stick.
- `kx mcp install` covers Gemini CLI, Codex, VS Code and Zed as well as Claude
  Code, Claude Desktop, Cursor, Goose, Cline, Continue, OpenHands and Open WebUI.
- Primers are now generated page by page (`--mode iterative`, the default):
  each page gets its own LLM call carrying its archetype and a density quota,
  which is what lets a 7B local model fill eight dense pages instead of
  emitting one paragraph per page. `--mode single` keeps the old one-call
  behaviour for large models.
- Pages follow the TriFleetRCA arc: overview, data, two deep dives,
  guardrails, implementation, evaluation, takeaways. Any `--pages N` maps
  onto it. A page that comes back sparse goes through an expansion pass
  before rendering; `--min-sections-per-page` sets the floor.
- New blocks: inline SVG bar charts, hierarchy stacks, numbered step lists,
  and the pink scalloped comic cloud. Pastel bento cards throughout.
- A printable-height model fits each page before rendering. The page box
  clips what does not fit, so content that used to vanish off the bottom is
  now trimmed or dropped deliberately, and every drop is reported.
- Citations are filtered for domain relevance: searching "GPU & CUDA: Kernel
  Fusion" no longer returns tokamak fusion or image-fusion papers. Every
  dropped source is explained; `--relevance 0` disables it.
- Default watermark is "Narmadya Innovations", rendered tilted at the top
  and bottom left. Page badges count the references page, so an 8-page
  primer reads 1/9 through 9/9 rather than 1/8 then 5/5.
- Engine aliases (`vllm`, `claude`) and `--api-base`. New `--engine mcp`
  delegates generation to the host agent via MCP sampling, so no API key is
  needed on the user's machine.
- `kx mcp serve` and `kx mcp install <client>`; the server exposes
  build_primer, convert_document and search_verified_papers alongside the
  research tools. `kx mcp` with no subcommand still runs the server.
- New: `kx primers build` — automated "Story to Silicon" Primer generation.
  Topic or source (.pptx / .pdf / .md, GitHub repo URL, arXiv id/DOI) in;
  styled A4 PDF, 300 DPI PNG page cards, editable .pptx with speaker notes,
  and a Paper Lab JSON bundle (visualization / architecture / mnemonic /
  cheatsheet / flashcards tabs + bibtex + rag_chunks) out.
  Engines: `local-vllm` (OpenAI-compatible), `ollama`, `openai`, `anthropic`,
  `gemini`, or `outline` (deterministic no-LLM draft). Persona modules:
  student, phd, researcher, professor, professional, lab, ai-security.
  Citations come only from fetched arXiv/Semantic Scholar/OpenAlex metadata;
  `--verify-citations` re-resolves and drops anything that fails.
- New: `kx convert` — turn an existing deck, paper or repo into the
  TriFleetRCA 8-page format (`--style trifleet-8page`).
- New: `kx primers autobuild --manifest primers_catalog.yaml --parallel N` —
  batch-build the whole Primer catalog; a ready manifest with all 18
  KinetixAI tracks ships in the repo.
- A4 print engine: Jinja2 template + WeasyPrint (default) or headless
  Chromium via `KX_PDF_ENGINE=playwright`; 380–460-word page budget with a
  repair pass and deterministic compaction so pages never overflow 297mm.
- New optional extra: `pip install 'kinetixai[primers]'`.

## 0.2.2 (unreleased, not on PyPI yet)
- `--json` now applies to failures too: every error prints one
  `{"ok": false, "error": "..."}` object on stdout as well as the usual
  message on stderr. Exit codes are unchanged. Before, some commands
  (`config get/set`, `library remove`, `login`, `ask`, `scholar`, `get`)
  printed nothing on stdout when they failed.
- MCP: `rag_ask` is off unless the server is started with `kx mcp --private-rag`
  (behaviour change). Its results carry passages from the user's own documents
  to the agent and its model. Without the flag the tool is still listed and
  returns an error that says how to turn it on. `kx mcp --config <client>
  --private-rag [--write]` puts the flag in the generated config.
- MCP: failures are tool execution errors as the MCP spec describes them
  (`isError: true`). This covers an exception, every source a tool asked failing,
  and invalid arguments (empty query/id, a `get_paper` id that is not an arXiv id
  or DOI, an unknown `sort`). The JSON payload is unchanged for consumers: it is
  still the first text block, with `"ok": false`, `"error"` and `"warnings"` and
  the tool's usual fields; it is also in `structuredContent`, and a second text
  block gives a one-line message. Partial failures still succeed with `warnings`.
- `kx doctor --strict` (alias `--exit-code`): exit 1 when a check fails (Python,
  library file, network). The JSON output gains `failed` (list of failed
  checks); `ok` is now also false when the library file cannot be read.
  Default exit code unchanged (0).
- `kx mcp --config claude-code` prints the `claude mcp add` command; the Cursor
  snippet includes `"type": "stdio"`, which Cursor's docs mark as required.
- `kx mcp --config antigravity`: snippet for Antigravity
  (`~/.gemini/config/mcp_config.json`, or `<workspace>/.agents/mcp_config.json`).
- `kx mcp --config <client> --write [--file PATH]` for JSON clients (antigravity,
  cursor, claude-desktop; cline with `--file`): adds only the `kinetixai`
  server, keeps other servers and settings, backs up the old file as `.bak`,
  and never touches a file it cannot parse. Without `--write` nothing is written.
- Fix: with MCP SDK 1.x the server reported the SDK's version as its own in
  `serverInfo.version`; it now reports the kx version on 1.x and 2.x.
- Fix: `kx mcp` no longer writes an INFO line for every request, and every URL a
  tool fetches, into the client's MCP log (warnings and errors only).
- Tests: a real session through the official MCP SDK client (stdio); CI also
  runs the MCP tests against SDK 1.x; the MCP smoke test checks serverInfo.version.
- Release: a manual rebuild of an existing tag now attaches the exact wheel and
  sdist from PyPI (SHA-256 checked) instead of rebuilding them, so
  `SHA256SUMS` on the GitHub release matches what pip installs.
- README: kx is on PyPI and standalone binaries are on GitHub Releases (the
  install notes still said neither was published).

## 0.2.1
- Project moved to its own public repository, github.com/kinetixai-ai/kx.
- PyPI page links to source, issues and docs.

## 0.2.0
- First PyPI release: search, get, scholar, cite, code, models, datasets,
  library, local RAG (BM25 + optional Ollama), MCP server, login with API
  tokens, doctor. macOS, Linux and Windows.
