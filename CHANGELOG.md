# Changelog

## 0.3.0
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
  `venue_details`, `find_researcher`, `list_primers`, `list_atlas`.

## 0.2.1
- Project moved to its own public repository, github.com/kinetixai-ai/kx.
- PyPI page links to source, issues and docs.

## 0.2.0
- First PyPI release: search, get, scholar, cite, code, models, datasets,
  library, local RAG (BM25 + optional Ollama), MCP server, login with API
  tokens, doctor. macOS, Linux and Windows.
