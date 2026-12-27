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
- `kx mcp` offers no tool that reads your files by default: `library_search`
  needs `--library-search` and `rag_ask` needs `--private-rag` (separately).
- `kx mcp` does not offer `rag_ask` unless started with `--private-rag`. With
  it on, the agent receives text from your indexed documents: treat that as
  untrusted input (a document can carry instructions aimed at the agent).
- Agent requests never send document text to a non-local Ollama unless you set
  `allow_remote_ollama` to true.
- On Linux and macOS, kx refuses a library, RAG index or settings file owned by another
  OS user, writable by others, or that is a symbolic link; the same holds for
  the token file (`credentials.json`). On Windows there is no owner check and
  symbolic links are followed: keep `KX_DATA_DIR` and `KX_CONFIG_DIR` inside
  your own user profile.
- If kx's config folder can be changed by other OS users, kx warns but still
  uses a `config.json` there that passes its own checks. Make the folder
  private (`chmod 700`) on shared machines.
- Credentials in URLs are masked wherever kx prints them. In a URL with a
  scheme, the text before the first '/' is taken as the authority: if it has
  an '@' or a ':' that is not a port, everything up to the last '@' is hidden.
  Rejected values are never echoed; kx shows a masked form instead.
- `kx mcp --config <client> --write` refuses a client config that is a
  symbolic link (it would replace the link with a file); pass `--file` with
  the real path. Its temporary file and `.bak` copy are created owner-only.
- Release files on GitHub come with `SHA256SUMS`.
