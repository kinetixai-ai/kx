# kx documentation

kx is the KinetixAI command line: research papers, code, models, venues and
KinetixAI's own Radar, Paper Explainer, Primers and Atlas, in your terminal and
in your AI agent (over MCP).

| Guide | Read it when you want to |
|---|---|
| [Getting started](getting-started.md) | Install kx and run your first commands in ten minutes |
| [Test kx from scratch](testing-from-scratch.md) | Check a new kx build end to end on a clean machine, step by step, with expected results |
| [Command reference](cli-reference.md) | Look up every command, option, environment variable and exit code |
| [MCP guide](mcp.md) | Connect kx to Claude, Cursor, Cline, Continue, Goose, OpenHands, Open WebUI or Antigravity |
| [Read, compare and take notes](reading-comparing-notes.md) | Read a whole paper in the terminal, compare papers, and keep notes next to them |
| [Local library and RAG](library-and-rag.md) | Keep papers on your machine and ask questions about your own documents |
| [Security model](security.md) | Understand what kx protects, how, and how to test it yourself |
| [Troubleshooting](troubleshooting.md) | Fix a problem, or collect what a bug report needs |

The [README](../README.md) has the short version, [SECURITY.md](../SECURITY.md)
the reporting policy, and [CHANGELOG.md](../CHANGELOG.md) what changed in each
release.

## Conventions in these guides

- Commands start with `kx` and can be pasted as they are. Lines starting with
  `#` are comments.
- `1706.03762` ("Attention Is All You Need") is used as the example paper, because
  everything in kx knows it.
- "Endpoint" means the KinetixAI site kx talks to: `https://kinetixai.ai` unless you
  change it.
- Every command takes `--json` for machine-readable output and `--help` for its
  options.
