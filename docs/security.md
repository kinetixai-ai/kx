# Security model

What kx protects, how, and how to check it yourself. To report a problem, use
the private channel in [SECURITY.md](../SECURITY.md).

## What kx handles

| Asset | Where it lives | Who may see it |
|---|---|---|
| Your API token | The OS keyring, or `credentials.json` (0600) in the config folder | The endpoint it was created for, over https, and no one else |
| Your library, PDFs and RAG index | The data folder, owner-only | You. An agent only with `--library-search` or `--private-rag` |
| Your settings | `config.json` (0600) | You |
| Data from the web (papers, feeds, repos) | A saved copy in the data folder | Shown to you and, through MCP, to your agent, always marked untrusted |

## The threats kx is built against

1. **A changed endpoint.** A settings file, CI variable or direnv file points kx at
   another site to collect your token.
   - `KX_TOKEN` goes only to `https://kinetixai.ai`, a loopback endpoint, or the one
     endpoint named in `KX_TOKEN_ENDPOINT`.
   - A stored token is used only for the endpoint it was stored for.
   - Endpoints are compared by scheme, host and port. A user name in the URL, or a
     look-alike host such as `kinetixai.ai.example.com`, does not match.
   - What this does not cover: a file that can set both `KX_TOKEN_ENDPOINT` and the
     endpoint can still choose where the token goes.
2. **Redirects and downgrades.** The site, or something between you and it, tries
   to move a request elsewhere.
   - API calls never follow a redirect, and plain http is refused except to this
     machine.
   - Feed requests, including redirects, stay on the endpoint's own scheme, host
     and port.
   - Every request has a total deadline: 60 s for a feed, 300 s for an API answer.
   - Response bodies are capped after decompression, so a compressed bomb stops at
     the cap.
3. **Hostile content.** Abstracts, feed text, repo descriptions or your own
   documents carry text aimed at you or your agent.
   - Control characters are dropped from everything kx prints, so text cannot
     move the cursor, recolour or rewrite your terminal.
   - `--open` and `kx open` open only http(s) links: no `file://`, `javascript:`
     or custom schemes.
   - Every MCP result is marked `content_trust: "untrusted"`. An endpoint's own
     reply cannot mark itself trusted.
   - RAG passages are fenced and escaped, and citations are checked.
   - A brief for a different paper than the one asked for is refused.
4. **Prompt-injected agents.** A model, steered by such text, tries to read your
   files or send data out.
   - No MCP tool reads or returns your token.
   - Tool arguments go only into fixed public API addresses, so a tool cannot
     reach a local address, a file or a cloud metadata service.
   - Text arguments are capped at 2,000 characters; results at 256 KB.
   - Nothing from your disk is offered unless you turn on `--library-search`,
     `--private-rag` or `--notes`. `read_paper` and `ask_paper` take arXiv papers
     only; a path or `file://` link is refused.
   - Notes are never returned by `rag_ask`; only the notes tools return them, and
     `notes_add` exists only with `--notes-write`. No tool edits or deletes notes.
5. **Shared files.** An import file, library or index that another user can change.
   - Import files attach only PDFs from safe folders.
   - On Linux and macOS, files owned by others, writable by others, or links are
     refused, and your own files are tightened to 0600.
6. **Leaks in output.** Tokens, passwords in URLs, your home folder.
   - The token is never printed.
   - Every URL kx prints has its user information hidden.
   - Paths for people to read show your home folder as `~`.
   - `kx diagnostics` carries no token and no library contents.
7. **Hostile PDFs.** A paper's PDF is built to hang or exhaust kx.
   - At most 60 MiB and 800 pages, caps on text per page and in total, and 3 minutes
     of extraction, in a separate process that is killed at the limit (with a memory
     limit on Linux). The standalone kx binary starts itself as that separate process.
     (`KX_PDF_IN_PROCESS=1` turns the separate process off; it exists for kx's own
     tests, not for normal use.)
   - pypdf 7.2 or newer: older releases have published memory-exhaustion and other
     advisories (for example CVE-2025-55197, fixed in 6.0.0).
   - An agent may download 25 new papers per server run; papers only an agent read are
     not added to the RAG index.
   - Only regular files are read: a pipe or device named `.pdf` is refused at once.
   - Saved text is private (0600) and read again when a local file's bytes change.
8. **Crashes and odd input.**
   - An argument over 8,192 characters is refused without echo.
   - Errors are one clear line with a stable exit code, never a traceback
     (`KX_DEBUG=1` shows one when you need it).
9. **The supply chain.**
   - Releases are published to PyPI through trusted publishing, from a workflow
     whose GitHub Actions are pinned to commits, with no stored checkout
     credentials and exact tool versions.
   - Release files come with `SHA256SUMS`, and the installer checks the SHA-256 of
     what it downloads.

## Check it yourself

### The test suite

```bash
python -m pytest -q
```

`tests/test_audit_1231.py` holds the regression tests for the protections above.
`tests/test_private_rag_boundary.py` covers the file boundary.

### The hostile-endpoint self-test

`tools/security-selftest/run.py` runs the installed kx against two local fake sites
(`good.test` and `evil.test`, with their own throwaway certificate authority) and a
recording proxy, and checks 38 attacks end to end. These include:

- token routing, including `KX_TOKEN_ENDPOINT` and stored tokens;
- redirects on four API routes and on feeds (to another host, and down to http);
- offline mode making no connection at all;
- gzip bombs, huge bodies and slow-drip servers;
- terminal escape codes and `file://` or `javascript:` links from a feed;
- secrets in `doctor`, `diagnostics`, `config show` and `--json` errors;
- hostile import files (absolute paths, `..`, `~`, links out) and whether any of
  their files reach the RAG index;
- every MCP tool over a real stdio session: no token, no home path, everything
  marked untrusted, nothing reaching evil.test, no file outside the indexed folder;
- `kx compare` redirects, hostile compare text and a compare bomb;
- `read_paper` refusing paths, the notes flags, and notes tools never revealing
  whether a file exists;
- pipes and devices named `.pdf`;
- 108 odd inputs with no traceback.

```bash
sudo sh -c 'echo "127.0.0.1 good.test evil.test" >> /etc/hosts'
python tools/security-selftest/run.py          # expect: 38/38 passed
sudo sed -i '' '/good.test evil.test/d' /etc/hosts   # macOS; on Linux: sudo sed -i ...
```

It uses ports 8443, 9443, 9080 and 9999 on 127.0.0.1 and sends nothing off the
machine.

### Static checks

```bash
pip install bandit pip-audit
bandit -q -r src/kinetixai        # expect no high or medium findings
pip-audit -l                      # expect no known vulnerabilities in dependencies
```
