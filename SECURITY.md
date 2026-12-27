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
- Every URL kx itself prints (settings, endpoints, Ollama, doctor probes)
  goes through `redact_url`, which hides user info. `mask()` is a backstop on
  free text and every `--json` string: in a token with a scheme it hides
  everything after the first '://' up to the last '@' (and user info before
  the scheme), unless the token has one '://', a port-less host ended by '/',
  and every '@' after that '/'. It errs towards over-masking (host:port paths
  and nested URLs are hidden) and runs in linear time. A password that
  contains whitespace or quotes is split and may partly show. A rejected URL is shown as scheme, host and path with user
  info, query and fragment replaced by `***`.
- `kx mcp --config <client> --write` refuses a client config that is a
  symbolic link (it would replace the link with a file); pass `--file` with
  the real path. Its temporary file and `.bak` copy are created owner-only.
- Response size caps count decoded bytes (gzip and deflate only; other
  encodings are refused), so a compressed bomb stops at the cap.
- Total deadlines bound every socket operation, so slow-drip headers, bodies
  or proxy CONNECT replies stop at the deadline.
- Endpoint and Ollama URLs with an '@' after the host are refused before any
  connection (the request would go to a different host than the one shown).
- Release files on GitHub come with `SHA256SUMS`.
