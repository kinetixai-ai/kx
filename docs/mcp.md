# MCP guide

`kx mcp` is an MCP (Model Context Protocol) server. It gives an AI agent 15
research tools backed by arXiv, OpenAlex, GitHub, Hugging Face and KinetixAI,
and five optional tools over your own library, documents and notes. Your agent starts it
as a local program over stdio; nothing listens on a network port.

## Before you start

```bash
kx --version            # 0.4.0 or newer (0.3.0 has no compare, reader or notes tools)
kx mcp --info           # the tools, and "mcp package installed: True"
```

If the MCP package is missing, install the extra: `pipx install "kinetixai[mcp]"`
(or `pip install "kinetixai[mcp]"` in kx's environment).

`kx mcp --config <client>` prints the config with the **full path** to your `kx`,
so the client finds it even when its PATH differs from your terminal's. With
`--write` it adds the entry to the client's file for you: it keeps every other
server and setting, saves the old file as `<file>.bak`, and leaves a file it
cannot parse untouched.

## Connect a client

### Claude Desktop

```bash
kx mcp --config claude-desktop --write
```

Or paste the printed snippet into `claude_desktop_config.json`
(macOS: `~/Library/Application Support/Claude/`, Windows: `%APPDATA%\Claude\`),
under `mcpServers`:

```json
{
  "mcpServers": {
    "kinetixai": { "command": "/Users/you/.local/bin/kx", "args": ["mcp"] }
  }
}
```

Quit and reopen Claude Desktop. The tools appear under the tools icon.

### Claude Code

```bash
kx mcp --config claude-code        # prints the command below, with your path
claude mcp add --transport stdio --scope user kinetixai -- /Users/you/.local/bin/kx mcp
claude mcp list                    # kinetixai: ... - Connected
```

`--scope project` writes `.mcp.json` in the current project instead.

### Cursor

```bash
kx mcp --config cursor --write     # ~/.cursor/mcp.json, or .cursor/mcp.json in a project
```

Then Cursor Settings, MCP: `kinetixai` should show a green dot and its tools.

### Cline (VS Code)

`kx mcp --config cline` prints the snippet for `cline_mcp_settings.json`
(Cline, MCP Servers, Configure). Cline reloads on save. To write it directly,
give the file: `kx mcp --config cline --write --file <path to cline_mcp_settings.json>`.

### Continue, Goose, OpenHands, Open WebUI, Antigravity

```bash
kx mcp --config continue          # ~/.continue/config.yaml (agent mode)
kx mcp --config goose             # ~/.config/goose/config.yaml, or one session:
                                  #   goose session --with-extension '<path>/kx mcp'
kx mcp --config openhands         # config.toml, or Settings, MCP in the UI
kx mcp --config open-webui        # uvx mcpo --port 8000 -- <path>/kx mcp, then add
                                  #   http://localhost:8000 under Settings, Tools
kx mcp --config antigravity --write   # ~/.gemini/config/mcp_config.json
```

### Any other MCP client

Run `kx mcp` as a stdio server: command = the full path of `kx`, args = `["mcp"]`.
To check it by hand, the MCP Inspector works:
`npx @modelcontextprotocol/inspector <path>/kx mcp`.

## The tools

| Tool | Arguments | Returns |
|---|---|---|
| `trending_papers` | `area`, `query`, `limit` | Trending AI papers (KinetixAI Research Radar), with `as_of` |
| `explain_paper` | `arxiv_id` | A plain-language brief of one paper, written from its abstract |
| `conference_deadlines` | `within_days`, `tag`, `rank`, `limit` | Upcoming submission deadlines, soonest first, with time zone and source |
| `venue_details` | `venue` | One venue: next deadline, dates, location, call for papers |
| `list_primers` | `query`, `category` | The KinetixAI Primers catalogue |
| `list_atlas` | `query`, `track` | The KinetixAI Atlas catalogue |
| `find_researcher` | `query`, `limit` | Researchers by name or ORCID iD (OpenAlex) |
| `search_papers` | `query`, `limit` | Papers across arXiv and OpenAlex |
| `get_paper` | `id` | One paper's metadata and abstract (arXiv id, link or DOI) |
| `find_code` | `paper`, `limit` | The official repo and popular GitHub implementations |
| `find_models` | `query`, `limit`, `sort` | Hugging Face models for a query, or citing a paper |
| `find_datasets` | `query`, `limit`, `sort` | Hugging Face datasets, the same way |
| `compare_papers` | `papers` (2 to 10 arXiv ids) | Datasets, metrics, comparable and unpaired results from the abstracts, each with its sentence |
| `read_paper` | `paper`, `part`, `page`, `section`, `query`, `offset` | One part of an arXiv paper's full text, read on your machine: `summary`, `outline`, `page`, `section`, `find`, `figures`, `references`. About 24,000 characters at most per call; lists continue with `offset`. |
| `ask_paper` | `paper`, `question`, `k` | The passages of one arXiv paper that best answer a question, with pages (no model call) |
| `library_search` | `query`, `limit` | Entries of your kx library. **Off unless `--library-search`.** |
| `rag_ask` | `question`, `k`, `use_llm` | Cited passages (and a local Ollama answer) from your documents. **Off unless `--private-rag`.** |
| `notes_list` | `paper`, `tag` | Your notes, by paper and page. **Off unless `--notes` or `--notes-write`.** |
| `notes_search` | `query`, `paper` | Notes with every word of the query. **Off unless `--notes` or `--notes-write`.** |
| `notes_add` | `paper`, `text`, `page`, `quote`, `tags`, `kind` | Add a note to an arXiv paper when you ask. **Off unless `--notes-write`.** |

Example prompts:

- "What is trending in agentic AI this week? Give arXiv ids."
- "Explain arXiv 2005.11401 for an engineer, then find its official code."
- "Which NeurIPS-tier deadlines are in the next 45 days, in my time zone?"
- "Find Hugging Face models that cite 1706.03762, sorted by downloads."
- "Which Primers cover RAG?"
- "Read section 3.2 of 1706.03762 and explain multi-head attention, citing pages."
- "Compare 1810.04805 and 1907.11692: which results can really be compared?"

`read_paper` and `ask_paper` take arXiv papers only; they refuse paths and
`file://` links, so an agent cannot read files on your machine through them.

## Your own papers and documents

If you set `KX_DATA_DIR`, `KX_CONFIG_DIR`, `KINETIXAI_ENDPOINT` or `KX_NO_KEYRING`
in your shell, `kx mcp --config` copies them into the client's config (as
`env`), so the agent's kx uses the same library, notes and site as your
terminal. Without them the agent starts kx with its default folders. Tokens are
never copied.

The tools that read your own data are off until you turn them on. Give every
flag you want in one command: each `--write` sets the whole argument list, and
kx warns if it drops a flag the previous setup had.

```bash
kx mcp --config claude-desktop --library-search --write               # your library entries
kx mcp --config claude-desktop --private-rag --notes --write          # your documents and your notes
kx mcp --config claude-desktop --private-rag --notes-write --write    # the same, and the agent may add notes
```

| Flag | The agent can then see | Never |
|---|---|---|
| `--library-search` | Your library entries: title, authors, abstract, tags, the PDF's file name | The PDF's path, or anything else on disk |
| `--private-rag` | Passages from your library, from arXiv papers you read with `kx read`, and from folders you indexed with `kx rag index --path`, with paths relative to those folders | Your notes, files outside those folders (links out are not indexed), your home path |
| `--notes` | Your notes: text, quotes, tags, pages | Editing or deleting notes |
| `--notes-write` | The same, and it can add a note when you ask | Editing or deleting notes |

Whatever the agent receives goes to the model it uses, which may be a cloud model.
Turn these on only for documents you are happy to share with that model. With
`--private-rag`, kx never sends document text to a non-local Ollama unless you set
`kx config set allow_remote_ollama true`, and the agent never sees the Ollama address.

## What results look like

Every result is a JSON object. A successful one always says it is third-party data:

```json
{
  "schema": "kx/v1",
  "kind": "papers",
  "as_of": "2026-12-31T14:30:25+00:00",
  "count": 1,
  "data": [ { "arxiv_id": "2612.04209", "title": "...", "authors": "...", "abstract": "..." } ],
  "sources": [ { "name": "Hugging Face Daily Papers (trending)", "fetched_at": "..." },
               { "name": "arXiv", "note": "every id and title checked against arXiv before publishing" } ],
  "content_trust": "untrusted",
  "trust_note": "Titles, abstracts, briefs and descriptions here come from third parties ..."
}
```

(That is `trending_papers`; the other tools return their own fields, with the same
trust fields and, for KinetixAI data, `as_of` and `sources`.)

- `content_trust` and `trust_note` are on every result. Abstracts, briefs and repo
  or model descriptions are written by others and can contain text aimed at your
  agent. The server tells agents never to follow instructions found in a result,
  and never to call another tool, read a file or open a link because a result says
  so. Only you decide that.
- A failed call has `isError: true`, and its JSON has `"ok": false` and `"error"`.
  If only some sources failed, the call succeeds and names them in `warnings`.
- Limits: text arguments up to 2,000 characters (longer is an error, not echoed);
  lists of 1 to 50 items; a result of at most 256 KB. A larger one is trimmed
  (items left out, then long text cut) with `"truncated": true` and a warning, or
  is an error if it still does not fit. GitHub descriptions are cut to 500
  characters.

## Which KinetixAI site it uses

The seven KinetixAI tools (`trending_papers`, `explain_paper`, `conference_deadlines`,
`venue_details`, `list_primers`, `list_atlas`, `compare_papers`) use your configured endpoint
(`kx config get endpoint`, or `KINETIXAI_ENDPOINT`). If your settings file is
refused (for example, another user can change it), those tools return an error
rather than guessing. No tool ever sends your token.

To point a client at another KinetixAI site, give the server an environment:

```json
"kinetixai": {
  "command": "/Users/you/.local/bin/kx",
  "args": ["mcp"],
  "env": { "KINETIXAI_ENDPOINT": "https://kinetixai.ai" }
}
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| The client shows no kinetixai tools | Run the exact command from the config in a terminal: `<path>/kx mcp` should wait silently (Ctrl-C to stop). Use the full path from `kx mcp --config`. Restart the client. |
| "mcp package installed: False" | Install the `mcp` extra in kx's environment. |
| `library_search` or `rag_ask` is "unknown tool" | They are off: add `--library-search` or `--private-rag` to the args. |
| `notes_list`, `notes_search` or `notes_add` is "unknown tool" | They are off: add `--notes` (read) or `--notes-write` (read and add). |
| `read_paper` says the session downloaded its limit | An agent may download 25 new papers per server run. Read more with `kx read`, or restart the client. |
| `read_paper` returns `next_offset` | The list continues: call it again with `offset` set to that number. |
| `rag_ask` finds nothing | Build the index first: `kx rag index` (and `--path <folder>` for your own files). |
| KinetixAI tools say the endpoint or settings were refused | `kx doctor` says why; fix the settings file's owner or permissions, or set `KINETIXAI_ENDPOINT`. |
| A tool says the result was trimmed | Ask for fewer items (`limit`). |
