# Changelog

## 0.4.0 (unreleased)
- `kx read PAPER`: read an arXiv paper (its open PDF) or a local PDF on your
  machine. Outline with section numbers and pages, `--page`, `--section`
  (by number or name), `--find`, `--figures`, `--refs` (with arXiv ids and
  DOIs), and `--ask` (best passages plus your notes, with an optional local
  Ollama answer checked against its citations). The text is saved privately,
  so later reads are instant and work offline. Caps: 60 MiB, 800 pages, 3
  minutes of extraction; only regular files; a changed file is read again.
- `kx compare PAPER...`: 2 to 10 arXiv papers side by side from KinetixAI's
  compare service (the website's Compare): datasets, metrics, comparable and
  unpaired results, each with its sentence. `--full` adds a full-text look from
  your machine (pages per dataset and metric, code links, limitations and
  ablation sections). Fails closed on a refused endpoint, like the feeds.
- `kx notes add|list|show|search|edit|rm|export`: notes, highlights, questions
  and todos on papers, with page, quote and tags, in one private file on this
  machine. Export to Markdown or JSON.
- `kx rag index` adds papers you read with `kx read` (arXiv) and your notes.
  `rag_ask` never returns notes to an agent.
- MCP: `compare_papers`, `read_paper` and `ask_paper` for every agent (arXiv
  papers only; paths and `file://` refused; about 24,000 characters per
  call). `notes_list` and `notes_search` with `--notes`; `notes_add` with
  `--notes-write`. Notes results are marked untrusted like every other result.
- Behaviour change for existing MCP setups: `compare_papers`, `read_paper` and
  `ask_paper` are on by default (public papers only). An agent may download 25
  new papers per server run, and papers only an agent read are not added to the
  RAG index until you open them with `kx read`.
- Safety: PDFs are read in a separate process with a wall-clock limit (and a
  memory limit on Linux); saved text is used only while its
  PDF is unchanged; pypdf 7.2 or newer (older releases have published
  advisories); downloads stay on https arXiv hosts; notes tools take no
  file paths; reference markers like [3] in a passage are no longer read as
  citations; the reader's answer labels your notes as notes; `kx compare
  --full` reads only the papers you named; compare replies are capped at 8 MiB.
- `KX_OFFLINE` and `--offline` make `kx read` and `kx compare` use no network.
- Not found (no such note, no PDF on arXiv, no compare service) exits 6.
- `kx mcp --config CLIENT --write` warns when it drops a flag the previous setup had.
- Notes refuse invalid tags with a clear message instead of dropping them.
- `tools/security-selftest`: 38 checks (compare redirect, hostile compare text,
  compare bomb, pipes and devices named .pdf, read_paper path refusal, notes
  flags and paths, offline read and compare).

## 0.3.0
- Fixes from testing on macOS: KinetixAI feed caches and the update check are
  written owner-only (no more "made ... private" warnings on the next command);
  deadlines show the venue's own time (for example 2027-01-04 23:59 AoE) and
  the exact UTC moment, where the UTC time was shown with the venue's zone;
  `kx rag ask --model default` uses your configured model; `kx rag ask` says
  when the closest passages do not mention a name in the question (a paper not
  in your library) and how to add it.
- Ollama cloud models (names ending in `:cloud` or `-cloud`) run on ollama.com,
  so kx treats them like a remote Ollama: not used for answers or embeddings
  unless you set `allow_remote_ollama`. `--model llama3.1` uses the installed
  tag (such as `llama3.1:8b`).
- `kx mcp --config CLIENT` copies `KX_DATA_DIR`, `KX_CONFIG_DIR`,
  `KINETIXAI_ENDPOINT` and `KX_NO_KEYRING` from your shell into the client's
  config, so the agent sees the same library (and notes) as your terminal.
  Existing `env` entries are kept; tokens and endpoints with a user name or
  password are never copied.
- KinetixAI commands: `kx radar` (Research Radar), `kx explain`, `kx venues
  deadlines|list|show`, `kx authors find|works`, `kx primers`, `kx atlas`,
  `kx lab` (My Paper Lab), `kx open`.
- Dated data: every KinetixAI result shows when its data is from and where it
  came from, warns when it is older than usual, and works offline from the
  saved copy (`--offline`, `KX_OFFLINE`, `kx cache info|clear`).
- Live research data: radar and deadlines use the site's newest verified
  update (`/api/research/feed`, `/api/research/conferences`) and its refresh
  status; `kx status` shows that status. Older sites keep working from the
  build copy.
- Researchers come from OpenAlex, including lookup by ORCID iD. Paper metadata
  falls back to OpenAlex and Crossref. Search uses arXiv and OpenAlex by
  default; Semantic Scholar is opt-in with `--source semantic`.
- Stable exit codes: 3 sign-in, 4 plan or rate limit, 5 network, 6 not found.
  Scripts that checked for exit code 1 on these errors need updating.
- `kx diagnostics`, a daily new-version notice (off in CI, or with
  `kx config set update_check off`), and `kx login` fails fast when it cannot
  prompt.
- MCP: `trending_papers`, `explain_paper`, `conference_deadlines`,
  `venue_details`, `find_researcher`, `list_primers`, `list_atlas`. The six that
  read kinetixai.ai fail closed (isError) when the settings file or endpoint is
  refused, like every other kx call to KinetixAI; `library_search` and `rag_ask`
  stay off unless turned on with `--library-search` / `--private-rag`.
- Security review fixes (31 Dec 2026):
  - `KX_TOKEN` is used only for https://kinetixai.ai, a loopback endpoint, or the
    endpoint named in the new `KX_TOKEN_ENDPOINT`. An endpoint changed by a
    settings file, a CI variable or a direnv file no longer receives it.
    **Behaviour change: scripts that use KX_TOKEN with a custom endpoint must set
    KX_TOKEN_ENDPOINT.** Endpoints are compared by scheme, host and port. Where
    KX_TOKEN is not sent, the token you stored for that endpoint with `kx login`
    is used, as before. This guards against an endpoint changed on its own; a
    file that can set both KX_TOKEN_ENDPOINT and the endpoint is not covered.
  - `kx library add --from-file`: a `pdf_path` is attached only when it is a `.pdf`
    inside the import file's own folder, in kx's own PDF folder, or already in your
    library (so your own export imports again on the same machine). Any other
    attachment is left off, with a warning, and the paper is still added. For a
    library entry, `kx rag index` reads only its attached `.pdf` (folders you
    index with `--path` still include Markdown and text).
    **Behaviour change:** restoring an export into a new or empty library adds the
    papers without PDFs kept elsewhere; download open PDFs again with
    `kx library add <ref> --pdf`, add local PDFs with `kx library add FILE.pdf`,
    or keep the PDFs next to the export file.
  - MCP: every tool result is marked `content_trust: "untrusted"` with a note,
    and the server instructions tell agents never to follow instructions found
    in results. GitHub repo descriptions are cut to 500 characters.
    **Behaviour change:** text arguments over 2000 characters are an error
    (not echoed); a result over 256 KB is trimmed (items left out, then long text
    cut, `truncated: true` and a warning) or, if it still does not fit, an error.
    New result fields: `content_trust`, `trust_note`, `truncated`, and in
    `rag_ask` `citations_checked`.
  - `explain_paper` and `kx explain` refuse a brief for a different paper than
    the one asked for, and label the grounding only when the site says so.
  - Local RAG: each passage is fenced as data in the prompt (its angle brackets
    escaped, so a document cannot open or close a passage), text that imitates a
    passage header is neutralised, and an answer citing a passage number it was
    not given is flagged (`citations_checked`, `[1, 2]` groups included).
  - Feeds are read only over https (or from a loopback endpoint), through a
    loopback-direct client, and their saved copies through kx's private-file
    checks. `kx open` and `--open` (including `kx search --open`) open only
    http(s) links. Offline mode (`--offline`, `KX_OFFLINE`) also skips the
    new-version check.
  - arXiv XML with a DTD is refused. DOIs with `?`, `#`, `..` or their
    percent-encoded forms are refused. The
    new-version notice shows only a well-formed version number.
  - Release automation: every GitHub Action is pinned to a commit, checkout keeps
    no credentials, and pip, the build tools and the build backend have exact
    versions (`packaging/release-tools.txt`, used as a constraint for the build).
- Hostile-endpoint fixes (found by running the real CLI and MCP server against
  local hostile sites): feed requests and their redirects stay on the
  endpoint's own scheme, host and port, with a 60 s total deadline; control
  characters are dropped from everything kx prints; paths for people to read
  show the home folder as `~`; an argument over 8,192 characters is refused
  (exit 2); errors are one line, never a traceback (`KX_DEBUG=1` shows it).
- New: `docs/` (getting started, command reference, MCP guide, library and
  RAG, security model, test from scratch, troubleshooting) and
  `tools/security-selftest` (30 hostile-endpoint checks against the installed kx).
- Includes every change prepared for 0.2.2 below. 0.2.2 was never published to PyPI;
  0.3.0 is the first release that carries it.

## 0.2.2 (never published; released as part of 0.3.0)
- **Behaviour change:** `kx library add` now exits 1 when any reference fails,
  not only when all of them do, so a script can trust the exit code. With
  `--json` it prints exactly one JSON object, now with `"ok"`, listing what was
  added and what failed; before, a failure printed a second `{"ok": false}`
  object first and stdout could not be parsed.
- `kx mcp` keeps answering after a malformed line (an empty line, garbage,
  truncated JSON, a batch array); a regression test now guards this. The
  bundled MCP SDK sends no JSON-RPC error for a line it cannot parse.
- A regression test shows `kx rag ask` stops at its total answer deadline
  (ANSWER_DEADLINE, 300 s) however slowly Ollama sends its reply.
- **Behaviour change (MCP):** `library_search` is off by default. It is only
  registered when the server is started with `kx mcp --library-search` (not in
  `tools/list` otherwise; calling it is an unknown-tool error). It is separate
  from `--private-rag`: each flag turns on only its own tool. Without either,
  no local file names, titles, authors, abstracts, paths or document text reach
  the agent through any tool, error or note. 0.2.1 users who used
  `library_search` must add `--library-search` (`kx mcp --config <client>
  --library-search --write` updates a JSON client config).
- `--json` now applies to failures too: every error prints one
  `{"ok": false, "error": "..."}` object on stdout as well as the usual
  message on stderr. Exit codes are unchanged. Before, some commands
  (`config get/set`, `library remove`, `login`, `ask`, `scholar`, `get`)
  printed nothing on stdout when they failed.
- MCP: `rag_ask` is off unless the server is started with `kx mcp --private-rag`
  (behaviour change). Its results carry passages from the user's own documents
  to the agent and its model. Without the flag the tool is not registered:
  it is not in `tools/list`, and a call to it is an unknown-tool error.
  `kx mcp --config <client>
  --private-rag [--write]` puts the flag in the generated config.
- MCP `rag_ask` with `--private-rag` is confined: it answers only from the
  current OS user's index (POSIX: an index owned by another user is refused),
  only with passages from library entries or files that still resolve inside an
  indexed folder or file, and with relative paths instead of absolute ones.
  `kx rag index` skips files that link outside the folder being indexed. The
  CLI (`kx rag ask`) is unchanged for the user's own terminal.
- Private files are checked on every read (POSIX): the index and library are
  opened without following symbolic links and refused when another OS user
  owns them (never accepted) or every user can change them. A file you own
  that the group or others can read or write (0.2.1 wrote 0644, or 0664 under
  umask 002) is tightened to 0600 on load; kx's data, `rag` and `pdfs`
  directories to 0700; PDFs copied with `--copy` are written 0600.
- **Behaviour change:** a symbolic-link `library.json` or `rag/index.json`
  (for example from stow or chezmoi) is refused, and so is every file on a
  drive that shows all files as writable by everyone (CIFS/SMB, WSL drvfs,
  some FAT/exFAT mounts). The message says why and what to do (replace the
  link with the file; keep `KX_DATA_DIR` on a local disk; or `chmod 600` a
  file you trust). Nothing is deleted.
- `config.json` is read and written like the library: 0600, through one
  handle without following links, and ignored with a warning (defaults used)
  when another OS user owns it or every user can write it. New setting
  `allow_remote_ollama` (default false): agent (`--private-rag`) requests send
  question and passage text to Ollama only when it is on this machine unless
  it is true; otherwise the agent gets passages only. The Ollama URL is never
  returned to the agent, and user:password is removed from it in CLI output.
- Fix: requests to a local Ollama ignore HTTP_PROXY / ALL_PROXY (httpx
  sends even localhost through them when NO_PROXY does not cover it), so text
  meant for this machine never goes through a proxy. A remote Ollama the user
  allowed keeps the user's proxy settings. "Local" means loopback by both the
  stdlib's and httpx's URL parsers (localhost, 127.0.0.0/8, ::1,
  ::ffff:127.0.0.1); anything ambiguous (a backslash, several "@", 127.1,
  0.0.0.0, a trailing dot) counts as remote, so agents do not use it.
- A `config.json` that is not valid JSON (or not an object) is a refusal
  too: reported to agents, and `kx config set` will not overwrite it.
  **Behaviour change:** before, `config set` replaced such a file.
- **Behaviour change:** `endpoint` and `ollama_url` (and `KINETIXAI_ENDPOINT`,
  `OLLAMA_HOST`) refuse URLs with a `?query` or `#fragment`, which can hold
  secrets; an old stored value like that is ignored with a warning that does
  not print it. When a local Ollama answers with a redirect, `rag_ask` says
  so in its note (nothing is followed).
- One function (`kinetixai.urls`) now decides the host of every URL kx uses
  and whether it is this machine, using httpx's parser and requiring the
  stdlib's to agree; the proxy bypass, the plain-http token rule, redirects
  and labels all ask it. **Behaviour change:** URLs that parsers or resolvers
  could read differently are refused at every entry point (`config set`,
  stored values, `KINETIXAI_ENDPOINT`, `OLLAMA_HOST`, `--endpoint`): more than
  one `@`, a backslash, whitespace or control characters, non-ASCII or empty
  hosts, a trailing dot (`localhost.`), and non-canonical IPv4 (`127.1`,
  `0x7f.0.0.1`, `127.000.000.001`), percent-encoded hosts
  (`%6c%6fcalhost`), the unspecified addresses `0.0.0.0` and `[::]`
  (`OLLAMA_HOST=0.0.0.0` still means localhost, as in Ollama), and schemes
  other than http/https in any case (`HTTP://` is fine; `file://` is not).
- **Behaviour change (CLI):** `kx rag ask` and `kx rag index` follow the same
  rule as agents: a non-local Ollama is used only with `allow_remote_ollama`
  true; otherwise passages only / a keyword index, with a note. `rag index`
  falls back to keyword search with a note when embeddings fail (an error
  with `--embeddings`), and `doctor` and `rag index` report an Ollama
  redirect. `kx doctor` skips the KinetixAI probe, and says why, when the
  configured endpoint or the settings file was refused.
- **Behaviour change:** the KinetixAI endpoint never takes `user:password@`
  (httpx would send it as Basic auth instead of the token). `ollama_url` may
  carry it only for a remote Ollama with `allow_remote_ollama` true; it is
  refused for a loopback Ollama. If a configured endpoint (settings file or
  `KINETIXAI_ENDPOINT`) is refused, commands that send the token or a question
  stop with an error instead of falling back to https://kinetixai.ai.
  The same applies when the whole settings file is refused (another owner,
  writable by everyone, a symbolic link, invalid JSON): `ask`, `login`,
  `whoami` and `logout` exit 2 and send nothing, unless `--endpoint` or a
  valid `KINETIXAI_ENDPOINT` is given. API calls never follow redirects (the
  request carries the token and maybe the question), for any endpoint.
- API errors whose body is not a JSON object are clean errors; a failed query
  embedding adds a note that keyword search was used; warnings name "kx's
  settings file (config.json)" rather than its full path.
- **Behaviour change:** a token file that other OS users can read or change
  (0644, 0640, 0660, 0666 ...) is refused, not tightened: the token may have
  been copied, so revoke it and log in again. A `config.json` the group can
  change (0660, 0664) is refused too (0644 is still tightened); a config
  folder others can change is flagged.
- **Behaviour change:** questions, like tokens, never go over plain http to a
  host other than this machine. A 200 answer kx cannot read (empty, HTML,
  not a JSON object, no answer or user field) is an error with a non-zero
  exit, not an empty answer or "token no longer valid".
- `kx doctor --offline` makes no network contact (a non-local Ollama is
  skipped, and says so); without `--offline` a non-local Ollama is checked
  only with `allow_remote_ollama`. `kx rag ask` notes when it skipped a
  non-local Ollama and used keyword search.
- The token file (`credentials.json`) is read and written like kx's other
  private files: no symbolic links, this OS user's only, 0600 (POSIX). A
  refused token file stops login/whoami/ask/logout with a message, sends
  nothing and is never overwritten.
- `kx mcp --config <client> --write` refuses a symlinked client config, and
  creates its temporary file and `.bak` owner-only with O_EXCL (a planted
  `.tmp` or `.bak` link is removed, not written through).
- Embeddings must be finite numbers within ±1e6 (a huge value no longer
  crashes `rag index`); Ollama answers are read as a stream and cut off past
  64 MiB (1 MiB for the model list); an index with invalid JSON or a
  malformed structure is reported as damaged ("rebuild it"), never as empty
  or a crash. Stored embeddings must have a hash, valid base64 and one
  dimension; cached and query vectors of another dimension fall back to
  keyword search with a note.
- Masking (a backstop for free text and `--json`; kx's own URL output goes
  through `redact_url`): text is split into tokens on whitespace, quotes, '<',
  '>', '|' and '`', and scanned in linear time. In a token with a scheme,
  anything before the scheme is masked like bare text, and everything after
  the first '://' up to the LAST '@' is hidden. The one exception: a token
  with a single '://' whose host is a plain name, IP or localhost WITHOUT a
  port, ended by '/', with every '@' after that '/'
  (https://medium.com/@user stays as it is). Bare 'u:pw@host' is hidden;
  e-mail addresses and BibTeX '@entries' are not. The rule errs towards
  over-masking: a host with a port (http://x.org:8080/a?e=a@b.org), a URL
  inside another URL, and an '@' in a query with no path are hidden too.
  Limits: a password containing whitespace or one of those separators is
  split, so its tail may show.
- Every response kx reads is capped (a transport wrapper on every client,
  proxy routes included): 128 MiB in general, 16 MiB for KinetixAI API
  answers, 1 MiB for doctor probes, 64 MiB for Ollama. The cap counts DECODED
  bytes: kx asks only for gzip or deflate, decodes them itself in bounded
  steps (a small compressed "bomb" stops at the cap) and refuses any other
  content encoding. API calls also have a 300 s total deadline; doctor has
  20 s per probe (six probes, so about 2 minutes at worst behind a slow
  proxy); the Ollama model list 10 s (and 1 MiB); Ollama embeddings 600 s
  per batch request (a large index has several batches) and 60 s for the
  question; written answers 300 s. The deadline bounds every socket
  operation (connect, a proxy's CONNECT reply, TLS, headers, body), so a
  server or proxy that dribbles its answer one line at a time stops at the
  deadline; it applies to each attempt and each redirect hop, and running
  out of it is not retried.
- `kx rag ask` gives up on Ollama's written answer after 120 s without data
  or 300 s in total, then shows the passages and says so (before, a single
  read could wait 10 minutes).
- `kx logout` looks in the keyring for the endpoint even when the settings
  say token_store=file or were refused, so a token is never left behind; if
  the token file is refused after a revoke, it reports exactly what happened
  (revoked on the server, removed from the keyring, file refused). Note:
  `whoami` and `ask` still use a token from the keyring when the token file
  is refused; only the refused file itself is not used.
- `kx logout` says exactly what happened and exits 1 whenever a token may
  still be valid or still stored: a keyring that cannot be read (nothing is
  sent), a keyring entry or token file that cannot be removed (no
  traceback), or a different stored token while KX_TOKEN is set (the
  KX_TOKEN token is revoked; the stored one is left alone and reported).
  It notes when KX_NO_KEYRING=1 meant the keyring was not checked.
- `kx get --pdf` and `kx library add --pdf` write the download to a fresh
  `.part` file (an old file or link there is removed first, then created
  with O_EXCL) and remove it if the download fails.
- `kx mcp --write` reads only a regular client config file (a FIFO or device
  is refused, without blocking) and copies its mode from the same open
  handle, never through a link.
- A URL with an '@' after the host (https://u:1234/x@127.0.0.1 goes to host
  'u', port 1234), or a percent-encoded '@' (%40) anywhere, is refused for
  the endpoint and Ollama before anything is sent; '@' is only allowed in
  the user info part, where that is allowed. A refused endpoint stops kx
  (the default is a remote server that would get the token); a refused
  OLLAMA_HOST or ollama_url warns and uses the local default
  (localhost:11434), so text still stays on this machine.
- Masking treats a percent-encoded '@' (%40, or %2540 decoded once, any
  case) like '@': refusal messages, redacted URLs and --json never show what
  comes before it (masked text shows it as '@').
- `ollama_model` and `embed_model` must be Ollama model names (letters,
  digits and . _ : / -, at most 200 characters, no '@').
- `kx rag status` checks the index file itself; it cannot tell offline that
  all stored vectors have a dimension the current embed model does not
  produce. That is found at question time: kx falls back to keyword search
  and says the index needs a rebuild.
- Stored embeddings that are empty, all zeros or hold NaN/Infinity, and
  passages whose stored hash does not match their text, make the index
  "damaged"; such query or new embeddings are not used (keyword search,
  with a note). `kx rag status` reports a damaged or refused index and exits
  1 (`{"ok": false, "index": null, "error": ...}` with --json).
- `kx logout` with KX_TOKEN says the KX_TOKEN token was revoked
  (`revoked_token` in --json) and that the variable is still set.
- Text kx prints from settings and warnings has C0/C1 control characters,
  DEL and bidirectional-override characters removed.
- A config folder that other OS users can change is flagged with a warning,
  but a `config.json` inside it that passes the file checks (this user's,
  0600, not a link) is still used; this is deliberate.
- `kx logout` exits 1 when the server did not confirm the revoke (an
  unreadable or empty answer, `ok` not true): the local token is still
  removed, and kx says the server token may still be valid. A 204 or
  `{"ok": true}` is success.
- `kx login` checks the token file before sending the token, whatever the
  store (saving to the keyring also cleans the file). When the settings file
  is refused, kx does not guess the keyring: it uses the file store with its
  checks. `kx doctor` shows why a token file was refused. `kx mcp --write`
  keeps the client config's own mode, writes `.bak` 0600 and refuses client
  configs over 4 MiB.
- A rejected URL setting or environment value is not echoed raw: messages say
  "the value given" with a masked form that keeps the scheme, host and path
  (`https://***@host/path?***`), with control characters and terminal escape
  sequences removed. Masking covers
  scheme-less values (`u:pw@host`) and passwords containing `@` (hidden up to
  the last `@` before the host). The `--json` backstop only changes URL-shaped
  tokens with user info; BibTeX, abstracts and e-mail addresses are unchanged.
- `kx rag ask` reports `local: false` (and the CLI no longer says nothing was
  sent) whenever the question went to a non-local Ollama, even if the reply
  was malformed or failed; `sent_to_ollama` lists what was sent.
- Every `--json` output masks user:password (and a token used as the user
  name) in any URL; `login`/`logout`/`whoami --json` print the masked
  endpoint. Masked URLs show `***@host`.
- Requests to a loopback KinetixAI endpoint do not follow redirects (a
  redirect is an error that says so); `kx doctor` probes a loopback endpoint
  without the proxy. Malformed Ollama replies (wrong model list, chat or
  embedding shapes) are handled as errors or "not running", never a crash.
- Requests to a loopback KinetixAI endpoint (development) ignore the proxy
  settings, so the bearer token is never sent through a proxy. Passwords in
  the endpoint URL are masked in `kx doctor`, login/whoami/logout/ask messages,
  API errors and settings warnings. A non-JSON answer from an Ollama URL (a
  proxy page, a captive portal) is a plain error, not a crash.
- A refused settings file is reported in every MCP tool result (`warnings`),
  and `kx config set` refuses to rewrite it (exit 1, nothing changed) instead
  of dropping the other settings. Passwords in URLs are masked in
  `kx config show/get/set`, `kx doctor` and errors.
- kx tightens only directories it manages (the platform data/config folders
  and `rag`/`pdfs`), through a handle (no link following), keeping setgid; a
  `KX_DATA_DIR`/`KX_CONFIG_DIR` the user chose is left alone with a notice.
  Every tightening prints a one-line notice.
- `kx rag index` reports reused cached embeddings (`reused_embeddings`);
  `--forget-all-paths` also drops the cache.
- `kx rag index` lists the folders it keeps from the previous index (also as
  `kept_paths` in `--json`), so folders from an index you did not build are
  never added silently. Library PDFs are read like indexed files: no symbolic
  links, 64 MiB cap.
  `kx rag index` never reuses a refused index's folders or embeddings. In
  confined answers a library passage must match an entry of the user's own
  library file. Windows has no owner check; the user profile's permissions
  are the boundary there.
- MCP: `library_search` returns a PDF's file name, not its absolute path.
  `rag_ask` marks results `"content_trust": "untrusted"` (prompt-injection
  warning), including an Ollama answer (`answer_trust`), and refuses questions
  over 2000 characters; `library_search` results are marked untrusted too.
  Indexing skips files over 64 MiB and stops at 50,000 passages; an index over
  256 MiB is neither written nor loaded (the size is checked before reading).
- The RAG index and the library file are written owner-only (0600; a new
  directory 0700). MCP tool error messages no longer include file paths or
  the home directory.
- Tests no longer depend on the machine's proxy settings (all proxy variables
  are cleared, both spellings).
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
