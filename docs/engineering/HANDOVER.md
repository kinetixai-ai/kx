# HANDOVER.md — kx engineering checkpoint

The resume point for any authorized engineering agent or engineer working on the KinetixAI command
line. Updated after every meaningful checkpoint, not only at the end of a mission. Never put an
API key, token or credential in here — this repository is public.

Read `AGENTS.md` first. The controlling directive and the wider programme state live in the
private `rpaut03l/kinetixai-labs` repository: `docs/directives/V10.md`,
`docs/engineering/HANDOVER.md`, `docs/engineering/WORKSTREAMS.md`.

**Checkpoint: 2026-12-01 · shared engineering instructions · agent: Claude Code session**

## Current workstream

Continuity mechanism: make these instructions tool-independent so the CLI can be worked on by any
authorized agent without depending on one session's context.

- Repository: `kinetixai-ai/kx`
- Branch: `chore/v101-agents-md`, based on `main`
- PR: draft against `main`

### Completed

- `AGENTS.md` — authoritative instructions: reading order, hard approval boundaries, the fixed
  0.2.2-then-0.3.0 release order, build and test commands, the security rules specific to the
  opt-in file tools and the MCP surface, protocol discipline, branch/commit/PR rules including
  attribution, continuity obligations and truthfulness rules.
- `CLAUDE.md` — thin Claude-specific entry point deferring to `AGENTS.md`.
- `.claude/skills/` — the four applicable skills (`protocol-integrations`, `security-privacy`,
  `release-quality`, `engineering-orchestrator`), adapted to point at this repository's
  `AGENTS.md` instead of a directive file that lives in the private repository. Plain Markdown, no
  hooks, no executable content.
- This file.

### Incomplete

Nothing outstanding in this workstream. No source code was changed.

### Tests executed, with actual results

Documentation only; no source change, so the suite was not re-run for this branch. CI must be
green before the PR is marked ready.

## Release state

| Item | Branch | PR | State |
| --- | --- | --- | --- |
| v0.2.2 release candidate | `fix/kx-release-consistency` | #1 | CI 12/12; 118/118 CLI option checks; 177 MCP tests. **Not released** — awaiting founder approval to merge, tag and publish. |
| v0.3.0 file-tool security | `chore/primers-build-rebase-0.2.2` | #2 | CI 12/12. Opt-in file tools with authorized directory roots, traversal and symlink defences, SSRF protection and resource limits. Queued behind 0.2.2. |

`pyproject.toml` on `main` reads `version = "0.2.1"`. The package name `kinetixai` is not published
yet, and the installers refuse PyPI unless `KX_SOURCE=pypi` is set deliberately — keep that
behaviour until the founder has published the release.

## Known limitations

- Standalone binaries are not released yet; the README says "coming with the first release" and
  must stay accurate.
- Optional features depend on extras (`rag`, `mcp`) and on Ollama being available for local
  models; absence must degrade with a clear message, and that path needs a test whenever it
  changes.

## Next exact engineering action

1. Open the draft PR for this branch; confirm no coding-tool footer and that the release credit
   line is present.
2. Resume the queued CLI work: verify PR #2 still rebases cleanly onto the 0.2.2 candidate, and
   extend A2A coverage per `protocol-integrations` without touching the 0.2.2 release branch.

## Required founder approvals, outstanding

1. Merge PR #1, tag v0.2.2, build binaries, publish to PyPI.
2. After 0.2.2 is out: merge and release PR #2 as v0.3.0.

Designated release credit: Created and released by ROHIT PATEL.
