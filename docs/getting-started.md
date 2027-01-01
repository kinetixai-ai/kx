# Getting started

Ten minutes from nothing to your first paper, venue deadline and AI-agent
connection.

## 1. Check Python

kx needs Python 3.10 or newer.

```bash
python3 --version
```

On a Mac that shows 3.9, install a newer Python with Homebrew
(`brew install python@3.12`) and use `python3.12` in the commands below.

## 2. Install

Pick one.

```bash
# The installer (macOS and Linux). It checks the download's SHA-256 before installing.
curl -fsSL https://kinetixai.ai/install.sh | sh

# With pipx, into its own environment (recommended if you already use pipx)
pipx install "kinetixai[rag,mcp]"

# With pip, into a virtual environment you manage
python3 -m venv ~/.kx-venv
~/.kx-venv/bin/pip install "kinetixai[rag,mcp]"
```

On Windows, in PowerShell: `irm https://kinetixai.ai/install.ps1 | iex`.

The extras are optional: `rag` adds PDF reading for `kx read` and `kx rag`, `mcp` adds the
MCP server for `kx mcp`, and `keyring` stores your token in the macOS Keychain
or your OS keyring. `kinetixai[all]` installs all three.

Check it:

```bash
kx --version        # kx 0.3.0
kx doctor           # Python, folders, endpoint, token and network checks
```

## 3. Try it

```bash
kx search "mixture of experts" -n 5      # papers from arXiv and OpenAlex
kx get 1706.03762                        # one paper, with its abstract
kx explain 1706.03762                    # KinetixAI's plain-language brief
kx code 1706.03762                       # the official repo and popular implementations
kx radar -n 10                           # what is trending in AI research now
kx venues deadlines                      # upcoming conference deadlines, soonest first
kx primers list                          # the KinetixAI Primers catalogue
kx cite 1706.03762                       # a BibTeX entry
```

Results from kinetixai.ai say how old their data is (`as of ...`) and where it
came from. Add `--json` to any command for machine-readable output.

## 4. Keep papers on your machine

```bash
kx library add 1706.03762 2005.11401 --tag rag
kx library list
kx rag index                             # build a local search index
kx rag ask "what is multi-head attention?"
```

Nothing here leaves your machine. See [Local library and RAG](library-and-rag.md).

### Read a paper and keep notes

```bash
kx read 1706.03762                       # outline with sections and pages
kx read 1706.03762 --section 3.2.1       # one section
kx read 1706.03762 --ask "what learning rate schedule?"
kx notes add 1706.03762 "Warmup 4000 steps" --page 7
kx compare 1810.04805 1907.11692         # two papers side by side
```

The PDF is read on your machine, and notes stay here. See
[Read, compare and take notes](reading-comparing-notes.md).

## 5. Sign in (optional)

`kx ask` (KinetixAI's research assistant) and `kx lab` (My Paper Lab) need an
account. Create a token at https://kinetixai.ai/account/tokens/ and:

```bash
kx login                 # paste the token when asked; it is never shown
kx whoami
```

The token is stored in your OS keyring (or an owner-only file) and sent only to
that endpoint. `kx logout` revokes it.

## 6. Connect your AI agent

```bash
kx mcp --config claude-desktop           # prints the snippet for Claude Desktop
kx mcp --config cursor --write           # or adds it to Cursor's file for you
```

Restart the client and ask it "What is trending in AI research this week?".
The [MCP guide](mcp.md) covers every supported client.

## Next

- [Command reference](cli-reference.md) for everything kx can do.
- [Security model](security.md) for what kx does with your token and files.
