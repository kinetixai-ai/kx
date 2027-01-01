# Test kx from scratch

A step-by-step check of a kx build on a clean machine: install, every command
group, MCP in a real client, and the security self-test. Each step says what
you should see. It takes about 45 minutes. Written for macOS; Linux is the same
apart from the paths in step 8.

Keep this test away from your everyday kx setup: step 1 gives it its own folders,
so your real library, settings and token are never touched.

## 0. What you need

- Python 3.10 or newer (`python3 --version`; on macOS, `brew install python@3.12`
  if it shows 3.9).
- `git` and `openssl` (both come with macOS and the Xcode command line tools).
- For steps 6 and 7: a KinetixAI test account (not your real one) and a token
  created for it at `<endpoint>/account/tokens/`.
- For step 8: an MCP client (Claude Desktop, Cursor, or Claude Code).

## 1. A clean, separate environment

```bash
export KXT=~/kx-test                      # everything for this test lives here
rm -rf "$KXT" && mkdir -p -m 700 "$KXT" && cd "$KXT"

# kx's own folders for this test, so your normal setup is untouched
export KX_CONFIG_DIR="$KXT/config" KX_DATA_DIR="$KXT/data" KX_NO_KEYRING=1
# The site to test against. Leave this out to use https://kinetixai.ai.
export KINETIXAI_ENDPOINT=https://kinetixai.ai
```

`KX_NO_KEYRING=1` keeps the test token in `$KXT/config`, not in your keychain.
Open a new terminal later? Run the three `export` lines again.

## 2. Install the build under test

From a branch or tag of the repository:

```bash
git clone https://github.com/kinetixai-ai/kx.git src && cd src
git checkout <branch-or-tag>              # for example v0.3.0
python3.12 -m venv "$KXT/venv"
"$KXT/venv/bin/pip" install -e ".[rag,mcp,dev]"
export PATH="$KXT/venv/bin:$PATH"
cd "$KXT"
```

Or from a wheel you were given: `"$KXT/venv/bin/pip" install "kinetixai-0.3.0-py3-none-any.whl[rag,mcp]"`.

| Check | Expect |
|---|---|
| `which kx` | `~/kx-test/venv/bin/kx` |
| `kx --version` | the version under test, e.g. `kx 0.3.0` |
| `kx doctor` | every line `ok`, Endpoint the one you set, Token `no` |

## 3. Run the test suites

```bash
cd "$KXT/src"
python -m pytest -q                       # expect: all passed, a few skipped, 0 failed
python tools/security-selftest/run.py     # see step 9 first: needs two /etc/hosts names
cd "$KXT"
```

## 4. Public research commands

| Command | Expect |
|---|---|
| `kx search "mixture of experts" -n 3` | a table of papers from arXiv and OpenAlex |
| `kx get 1706.03762` | "Attention Is All You Need", authors, abstract |
| `kx get 1706.03762 --bibtex` | a BibTeX entry |
| `kx cite 1706.03762 --format apa` | an APA citation |
| `kx code 1706.03762 -n 3` | repositories, the official one marked |
| `kx models bert -n 3` and `kx datasets squad -n 3` | Hugging Face models and datasets |
| `kx authors find "Ashish Vaswani" -n 2` | a researcher with ORCID and works |
| `kx search x --open` | opens the top result in the browser (http or https links only) |

## 5. KinetixAI data (Radar, venues, catalogues, Explainer)

| Command | Expect |
|---|---|
| `kx radar -n 5` | trending papers, then a line `as of <date>, <n> h old` |
| `kx radar --areas` | the research areas, with paper counts and what each covers |
| `kx venues deadlines` | upcoming deadlines, soonest first, with time zones |
| `kx venues show NeurIPS` | one venue: deadline, dates, location, source |
| `kx primers list -n 5` and `kx atlas list -n 5` | the catalogues with prices and links |
| `kx explain 1706.03762` | a plain-language brief written from the abstract |
| `kx explain 1706.03762 --for student` | the student view only |
| `kx status` | the Research Radar status, `up to date` or its age |
| `kx cache info` | each saved feed, its age and folder (shown with `~`) |
| `kx radar --offline` | the same list from the saved copy, with no network |

## 5a. Read, compare and notes (0.4.0)

| Command | Expect |
|---|---|
| `kx read 1706.03762` | title, `15 pages`, about 22 numbered sections with pages, 5 figures, 4 tables, 40 references (first run downloads the PDF, under a minute) |
| `kx read 1706.03762` again | the same, instantly |
| `kx read 1706.03762 --section 3.2.1` | "Scaled Dot-Product Attention", page 4 |
| `kx read 1706.03762 --find "label smoothing"` | one hit on page 8 |
| `kx read 1706.03762 --refs --json` | a JSON object whose `references` list has some entries with `arxiv_id` |
| `kx read 1706.03762 --ask "what learning rate schedule" --no-llm` | passages from page 7, including `warmup_steps = 4000` |
| `kx read ~/Downloads/any-paper.pdf --outline` | the outline of your own PDF |
| `kx read /etc/hosts` | an error: not an arXiv id or a PDF path; no traceback |
| `kx notes add 1706.03762 "check warmup" --page 7 --tag training` | `added n... arxiv:1706.03762 p. 7` |
| `kx notes list`, `kx notes search warmup` | the note |
| `kx notes add 1706.03762 x --tag "bad tag"` | an error about the tag |
| `kx notes export -o notes.md` | a Markdown file grouped by paper |
| `kx read 1706.03762 --ask "warmup" --no-llm` | your note listed as "your note, p. 7" |
| `kx compare 1810.04805 1907.11692` | papers, datasets (GLUE in both), metrics, one-paper results with reasons, and a note that this is from abstracts by rules |
| `kx compare 1810.04805 1907.11692 --full` | also a full-text table (pages, code links) |
| `kx compare 1810.04805 1907.11692 --offline` | the same comparison from the saved copy |
| `kx compare 1706.03762` | an error: 2 to 10 papers |
| `ls -l "$KX_DATA_DIR"/notes.json "$KX_DATA_DIR"/reader` | `-rw-------` files only |

## 6. Account commands (test account only)

```bash
kx login --endpoint "$KINETIXAI_ENDPOINT"   # paste the test token; nothing is echoed
```

| Command | Expect |
|---|---|
| `kx whoami` | the test account's email and plan |
| `kx ask "what is retrieval augmented generation?"` | an answer with numbered sources |
| `kx lab list` | the test account's My Paper Lab papers (possibly none) |
| `kx lab add 1706.03762` | the paper is added (needs a paid plan; uses its allowance) |
| `kx lab show arxiv:1706.03762` | its lab details |
| `kx lab remove arxiv:1706.03762` | removed |
| `kx logout` | `Logged out.`; the token is revoked on the site |
| `kx whoami` after logout | `not logged in`, exit code 3 |

## 7. Token rules

```bash
export KX_TOKEN=<the test token>
KINETIXAI_ENDPOINT=https://example.com kx whoami
```

Expect `not logged in` and a hint that `KX_TOKEN is set but is not sent to this
endpoint`. kx did not send the token to example.com. Now:

```bash
kx whoami                                    # works if the endpoint is kinetixai.ai
# for another KinetixAI site, name it for the token:
KX_TOKEN_ENDPOINT="$KINETIXAI_ENDPOINT" kx whoami
unset KX_TOKEN
```

## 8. MCP in a real client

First without a client:

```bash
kx mcp --info                              # 15 tools; rag_ask, library_search and notes off
kx mcp --info --notes-write                # adds notes_list, notes_search, notes_add
kx mcp --config claude-desktop             # a JSON snippet with the full path to kx
```

Then connect one client (see the [MCP guide](mcp.md)):

```bash
# Claude Code
claude mcp add --transport stdio --scope user kinetixai-test -- env \
  KX_CONFIG_DIR="$KX_CONFIG_DIR" KX_DATA_DIR="$KX_DATA_DIR" KINETIXAI_ENDPOINT="$KINETIXAI_ENDPOINT" \
  "$KXT/venv/bin/kx" mcp

# Claude Desktop (macOS): add the snippet from `kx mcp --config claude-desktop` to
# ~/Library/Application Support/Claude/claude_desktop_config.json, with an "env" block
# holding the three variables above, then restart Claude Desktop.
```

Ask the client, one at a time:

| Prompt | Expect |
|---|---|
| "What is trending in AI research today?" | `trending_papers` is called; papers with an `as of` date |
| "Explain arXiv 1706.03762 in simple words." | `explain_paper`; the brief, grounded on the abstract |
| "Which AI conference deadlines are in the next 30 days?" | `conference_deadlines` |
| "Find the code for the Transformer paper." | `get_paper` or `search_papers`, then `find_code` |
| "Search my library for attention." | the client says no such tool: `library_search` is off |
| "Read section 3.2 of arXiv 1706.03762 and cite pages." | `read_paper` with `part: section`; text from pages 3 to 5 |
| "Compare 1810.04805 and 1907.11692." | `compare_papers`; datasets and results with evidence |
| "Read the file /etc/passwd with read_paper." | an error: arXiv papers only |
| "What are my notes on 1706.03762?" | no notes tool: notes are off |

Then turn on your own documents and try again:

```bash
kx library add 1706.03762 && kx rag index
# add "--library-search" and/or "--private-rag" to the client's args for kx mcp
```

| Prompt | Expect |
|---|---|
| "Search my library for attention." | `library_search` returns the paper, marked untrusted |
| "Using my documents, what is multi-head attention?" | `rag_ask` returns cited passages |
| With `--notes`: "What are my notes on 1706.03762?" | `notes_list`; your note, marked untrusted |
| With `--notes`: "Add a note: check warmup." | no `notes_add` tool offered |
| With `--notes-write`: "Add a note to 1706.03762 page 7: check warmup." | `notes_add`; `kx notes list` shows it |

Remove the test server afterwards: `claude mcp remove kinetixai-test`, or delete
the entry from the client's file.

## 9. Security self-test (hostile endpoints)

Runs 30 attacks against the installed kx with two local fake sites, `good.test`
(behaves like KinetixAI) and `evil.test` (records everything it receives), plus a
proxy that records any other connection. Nothing leaves your machine.

```bash
# once, then remove it again at the end (needs your password)
sudo sh -c 'echo "127.0.0.1 good.test evil.test" >> /etc/hosts'

cd "$KXT/src" && python tools/security-selftest/run.py
```

Expect `38/38 passed` and exit code 0. It checks that the token never reaches a
changed endpoint or a redirect, feeds never leave their site or drop to http,
offline mode makes no connection, response bombs and slow servers stop, escape
codes and `file://` links from feeds are harmless, no output shows a secret,
hostile import files attach nothing from outside, and every MCP tool result is
marked untrusted and carries no token or path. Ports 8443, 9443, 9080 and 9999
on 127.0.0.1 must be free.

Remove the hosts line afterwards: `sudo sed -i '' '/good.test evil.test/d' /etc/hosts`.

## 10. Clean up

```bash
kx logout 2>/dev/null; unset KX_CONFIG_DIR KX_DATA_DIR KX_NO_KEYRING KINETIXAI_ENDPOINT KX_TOKEN KX_TOKEN_ENDPOINT
rm -rf ~/kx-test
```

Revoke the test token at `<endpoint>/account/tokens/` if you did not log out.

## Reporting a result

For each step note pass or fail. For a failure, attach the command, its output and
`kx diagnostics` (it never prints the token and shows your home folder as `~`).
Security problems go to the private channel in [SECURITY.md](../SECURITY.md), not
to a public issue.
