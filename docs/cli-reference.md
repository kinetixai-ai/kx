# Command reference

Every command, grouped by what it is for. Each takes `--help` and `--json`
(machine-readable output on stdout; messages stay on stderr), except
`kx notes export`, which takes `--format json`. Short options are per command:
on `kx read`, `-f` is `--find` and `-k` the number of passages; on
`kx notes export`, `-f` is `--format`; on `kx notes add`, `-k` is `--kind`.

## Papers, code and people (public sources)

| Command | What it does |
|---|---|
| `kx search QUERY [-n N] [-s SOURCE] [--open]` | Search papers across arXiv and OpenAlex (`-s all`, the default), one of them (`-s arxiv`, `-s openalex`), or Semantic Scholar (`-s semantic`, only when you ask). `--open` opens the top result. |
| `kx get ID [--pdf] [-o DIR] [--bibtex]` | One paper by arXiv id, arXiv or Hugging Face link, or DOI, with its abstract. `--pdf` downloads the open PDF. |
| `kx cite REF [-f bibtex\|apa]` | A citation for one paper. |
| `kx code PAPER [-n N]` | The paper's official repository and popular GitHub implementations. |
| `kx models QUERY [-n N] [--sort downloads\|likes\|trending\|updated] [--task TAG]` | Hugging Face models for a query, or that cite a paper (give an arXiv id). |
| `kx datasets QUERY [-n N] [--sort ...]` | Hugging Face datasets, the same way. |
| `kx authors find QUERY [-n N]` | Researchers by name, ORCID iD or OpenAlex id (OpenAlex). |
| `kx authors works ID` | A researcher's works. |
| `kx scholar NAME [-n N]` | Researchers by name, with affiliation and citation counts. |

```bash
kx search "retrieval augmented generation" -n 5 --json | jq '.[].title'
kx get 10.48550/arXiv.1706.03762 --bibtex
kx code 2005.11401 -n 3
kx models 1706.03762 --sort likes
```

## KinetixAI data

These read kinetixai.ai's public data feeds. Each result says how old it is
(`as of ...`). A copy is saved, so `--offline` works without a network, and
`--refresh` asks the site for the newest one.

| Command | What it does |
|---|---|
| `kx radar [WORDS] [-a AREA] [-n N] [--areas] [--open N]` | Trending AI papers from the KinetixAI Research Radar, sorted into research areas. `--areas` lists the areas; `--open N` opens paper N on arXiv. |
| `kx explain PAPER [--for student\|engineer\|researcher\|...] [--open]` | KinetixAI's plain-language brief of an arXiv paper, written from its abstract: simple explanation, method, results, open questions. `--open` opens the full explainer with its 3D map. |
| `kx venues deadlines` | Upcoming submission deadlines, soonest first, with days left, time zone and source. |
| `kx venues list [WORDS] [-t TAG] [--rank R] [--all] [-n N]` | Every venue KinetixAI tracks. |
| `kx venues show VENUE [--open]` | One venue: deadline, dates, location, call for papers. |
| `kx primers list [WORDS] [--category C] [--level L]` / `kx primers show SLUG` | The Primers catalogue. |
| `kx atlas list [WORDS] [--track T] [--level L]` / `kx atlas show SLUG` | The Atlas catalogue of 50-page subject guides. |
| `kx status` | How current the Research Radar and deadlines are. |
| `kx cache info` / `kx cache clear` | The saved copies: what, how old, where; or delete them. |
| `kx open [PAGE]` | Open a kinetixai.ai page: home, radar, venues, explain, lab, paper-lab, primers, atlas, careers, pricing, tokens, account, cli, docs. |

```bash
kx radar "mixture of experts" -a agentic-ai -n 5
kx explain 1706.03762 --for engineer
kx venues deadlines --json | jq '.data[] | {acronym, days_left, submission: .next.submission_at}'
kx primers list --category rag
```

## Account (needs a token)

| Command | What it does |
|---|---|
| `kx login [--token-stdin] [--endpoint URL]` | Sign in with a token from `/account/tokens/`. It is read without echo, checked, then stored for that endpoint. |
| `kx whoami` | The signed-in account and plan. |
| `kx logout` | Revoke this machine's token on the site and forget it. Exits 1 if a token may still be valid, saying what is left. |
| `kx ask QUESTION` | KinetixAI's research assistant, with numbered sources. |
| `kx lab list` / `kx lab add LINK [--open]` / `kx lab show KEY` / `kx lab remove KEY` | My Paper Lab. Adding a paper builds its lab and uses your plan's allowance; papers already built are instant and free. |

```bash
echo "$KINETIXAI_TOKEN" | kx login --token-stdin      # in scripts
kx ask "how does speculative decoding work?"
kx lab add https://arxiv.org/abs/2005.11401 --open
```

## Read, compare and take notes (on your machine)

| Command | What it does |
|---|---|
| `kx read PAPER` | Title, counts, outline and your notes count for an arXiv paper or a local PDF. The full text is read on your machine and saved. |
| `kx read PAPER --outline` / `--page 3-5` / `--section 3.2` / `--find WORDS` / `--figures` / `--refs` | One view of the paper. |
| `kx read PAPER --ask QUESTION [-k N] [--no-llm] [--model NAME]` | The best passages of the paper and your notes on it, with pages; a local Ollama answer unless `--no-llm`. |
| `kx compare PAPER PAPER... [--full]` | 2 to 10 arXiv papers side by side: datasets, metrics, comparable and unpaired results, with evidence. `--full` adds a full-text look from your machine. |
| `kx notes add PAPER [TEXT] [--page N] [--quote Q] [--tag T] [--kind K]` | Add a note, highlight, question or todo. |
| `kx notes list [PAPER] [--tag T] [--kind K]` / `kx notes search WORDS [--paper P]` / `kx notes show ID` | Find notes. |
| `kx notes edit ID [TEXT] [--tag T] [--page N] [--kind K]` / `kx notes rm ID` | Change or remove one. |
| `kx notes export [PAPER] [-f md\|json] [-o FILE]` | Export, grouped by paper in page order. |

`kx read` and `kx compare` also take `--refresh`, `--offline` and `--json`.
See [Read, compare and take notes](reading-comparing-notes.md).

```bash
kx read 1706.03762 --section 3.2.1
kx compare 1810.04805 1907.11692 --full
kx notes add 1706.03762 "Warmup 4000 steps" --page 7 --tag training
```

## Local library and RAG (on your machine)

| Command | What it does |
|---|---|
| `kx library add REF... [--pdf] [--copy] [-t TAG] [--from-file FILE]` | Add papers by id, link or DOI, or import a JSON file. `--pdf` downloads the open PDF for `kx rag`. |
| `kx library list` / `kx library search WORDS` / `kx library remove REF` | Look through or edit the library. |
| `kx library export [-f bibtex\|apa\|json] [-o FILE]` | Export it. |
| `kx rag index [-p PATH]... [--forget PATH] [--no-embeddings]` | Build the local search index from the library, papers you read with `kx read`, your notes, and any folders you add. |
| `kx rag ask QUESTION [--no-llm] [-m MODEL]` | Answer from your own documents with cited passages (a local Ollama writes the answer; `--no-llm` gives passages only). |
| `kx rag status` | What is indexed. |

See [Local library and RAG](library-and-rag.md).

## Agents

| Command | What it does |
|---|---|
| `kx mcp [--private-rag] [--library-search] [--notes\|--notes-write]` | Run the MCP server on stdio (your agent starts it). |
| `kx mcp --info` | The tools it offers and whether the MCP package is installed. |
| `kx mcp --config CLIENT [--write [--file PATH]] [--private-rag] [--library-search] [--notes\|--notes-write]` | Print, or add, the config for a client. |

See the [MCP guide](mcp.md).

## Setup and support

| Command | What it does |
|---|---|
| `kx --version` | The installed version. |
| `kx doctor [--offline] [--strict]` | Check Python, folders, sign-in, extras, Ollama and the network. `--strict` exits 1 when a check fails. |
| `kx diagnostics` | A block to paste into a bug report: versions, settings and checks, never the token, no library contents, home shown as `~`. |
| `kx config show` / `kx config get KEY` / `kx config set KEY VALUE` | Settings: `endpoint`, `limit`, `ollama_url`, `ollama_model`, `embed_model`, `token_store` (auto or file), `allow_remote_ollama` (true or false), `update_check` (on or off). |

## Environment variables

| Variable | Effect |
|---|---|
| `KINETIXAI_ENDPOINT` | The KinetixAI site to use (default `https://kinetixai.ai`). |
| `KX_TOKEN` | A token for CI and scripts. Used only for `https://kinetixai.ai`, a loopback endpoint, or the endpoint in `KX_TOKEN_ENDPOINT`. Never written anywhere. |
| `KX_TOKEN_ENDPOINT` | The one other endpoint `KX_TOKEN` may be sent to. |
| `KX_CONFIG_DIR`, `KX_DATA_DIR` | Where settings and tokens, and the library, index and saved feeds, live. |
| `KX_OFFLINE=1` | No network at all: saved copies only, and no new-version check. Also applies to the `read_paper`, `ask_paper` and `compare_papers` MCP tools. |
| `KX_NO_KEYRING=1` | Keep the token in the owner-only file, not the OS keyring. |
| `KX_NO_UPDATE_CHECK=1` | No daily new-version notice (it is also off in CI and when not in a terminal). |
| `KX_NON_INTERACTIVE=1` | Never prompt. |
| `KX_DEBUG=1` | Show the full Python traceback of an unexpected error. |
| `OLLAMA_HOST` | The Ollama server for `kx rag`. |
| `GITHUB_TOKEN` / `GH_TOKEN`, `HF_TOKEN` | Higher rate limits at GitHub and Hugging Face; never stored. |
| `OPENALEX_API_KEY` | An OpenAlex key, if you have one. |

## Exit codes

Scripts can rely on these; a number never changes meaning.

| Code | Meaning |
|---|---|
| 0 | Success (an empty result is still success). |
| 1 | Something failed that is not covered below. |
| 2 | Usage: a bad flag, value or argument (also an argument over 8,192 characters). |
| 3 | Sign-in needed, or the token was refused. |
| 4 | Your plan or quota does not cover this right now. |
| 5 | A service could not be reached, timed out or is down. |
| 6 | The thing you asked for does not exist. |

With `--json`, a failure prints one JSON object `{"ok": false, "error": "..."}` on
stdout as well.
