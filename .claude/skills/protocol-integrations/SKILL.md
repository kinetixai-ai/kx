---
name: protocol-integrations
description: Implement interoperable CLI, API, MCP and A2A safely.
---

# Protocol Integrations

Read `AGENTS.md` in this repository first; the controlling directive and the wider programme state live in the private `rpaut03l/kinetixai-labs` repository (`docs/directives/V10.md`, `docs/engineering/`). Verify actual current source and permissions.

## Workflow

Pin actual supported protocol revisions and SDK versions; inspect existing CLI commands and scopes. MCP: handshake, tool discovery, schemas, error semantics, scopes, expiry, revocation and opt-in private/file operations. A2A: capability card, authenticated task lifecycle, ownership, cancellation, idempotency and bounded artifacts. Do not conflate MCP tools and A2A delegation. Test actual clients where available; evaluate Antigravity supported interfaces, no desktop dependency. v0.2.2 independent; v0.3.0 file tools restrict authorized roots, symlinks, SSRF and resource limits. Deliver interoperability matrix and real protocol traces; no unsupported integration marketing.

## Evidence and exit

Report exact SHA, files, tests, failures/skips, screenshots or benchmark artifacts where relevant, PR/preview status and remaining approval. If blocked, continue independent work. Never fabricate evidence.

## Reference

https://modelcontextprotocol.io/specification/latest
https://a2a-protocol.org/latest/specification/
