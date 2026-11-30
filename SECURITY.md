# Security

Please report security problems privately, not in public issues:
use the "Report a vulnerability" button on this repository's Security tab.

Include what you found, how to reproduce it, and which version of kx
(`kx --version`). We aim to reply within three working days.

What kx does to keep you safe:
- Your API token is kept in the OS keychain when `keyring` is installed,
  otherwise in an owner-only file. kx never prints it and never sends it
  over plain http except to localhost.
- `kx rag` runs on your machine; with a local Ollama nothing leaves it.
- Release files on GitHub come with `SHA256SUMS`.
- Tools that read or write local files are off for agents (MCP) unless you
  start the server with `--allow-file-tools`, and then they stay inside the
  folders you name with `--allow-dir`. Paths with `..`, `~`, absolute,
  drive or UNC paths and symlinks are refused. On the command line, `kx convert`
  and `kx primers build` stay inside the current folder and `allowed_dirs`.
- Links that come from paper metadata (PDF downloads) are fetched over https
  only, never to private, loopback, link-local or cloud metadata addresses
  (checked again on every redirect), with a size cap and a PDF type check.
- Source files, PDF pages, slides, total output size and MCP build time are
  capped; each limit has an environment variable (`KX_MAX_INPUT_BYTES`,
  `KX_MAX_PDF_PAGES`, `KX_MAX_SLIDES`, `KX_MAX_OUTPUT_BYTES`,
  `KX_MAX_DOWNLOAD_BYTES`, `KX_BUILD_TIMEOUT`).
