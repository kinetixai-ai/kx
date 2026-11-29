# Changelog

## 0.2.2 (unreleased, not on PyPI yet)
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
