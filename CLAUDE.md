# CLAUDE.md

Claude Code entry point for `kinetixai-ai/kx`.

**The engineering instructions live in [`AGENTS.md`](AGENTS.md). Read it first — it is the
authoritative, tool-independent instruction file. This file only adds Claude-specific notes.**

Then read `docs/engineering/HANDOVER.md` for the last checkpoint and the next exact action.

## Claude-specific notes

- The skills in `.claude/skills/` are the subset that applies to the CLI: `protocol-integrations`,
  `security-privacy`, `release-quality`, `engineering-orchestrator`. Load the relevant one with the
  Skill tool before implementing in that domain; read the `SKILL.md` directly if skill discovery
  is unavailable. They grant no tools, credentials or permissions and contain no executable code.
- This repository is public. Nothing internal, unreleased-by-name or credential-shaped goes in a
  commit, a comment or `--help` output.
- The approval boundaries in `AGENTS.md` §2 are hard limits: no merge to `main`, tag, binary
  build or PyPI publication without explicit founder approval. Release order is 0.2.2 then 0.3.0.
- Attribution: commits and PR text carry no coding-tool name, trailer or link. See `AGENTS.md` §6.
