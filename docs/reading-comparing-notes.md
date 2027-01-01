# Read, compare and take notes

kx 0.4 can read a whole paper, compare papers side by side, and keep your notes
next to them. Everything here runs on your machine: the paper's PDF is read on
your computer, and your notes stay in one private file. Nothing you read or
write is sent to KinetixAI.

| You want to | Command |
|---|---|
| See what a paper contains | `kx read 1706.03762` |
| Jump to one section | `kx read 1706.03762 --section 3.2.1` |
| Find every place a term appears | `kx read 1706.03762 --find "label smoothing"` |
| Ask a question about one paper | `kx read 1706.03762 --ask "what learning rate schedule?"` |
| Compare 2 to 10 papers | `kx compare 1810.04805 1907.11692` |
| Keep a note on a page | `kx notes add 1706.03762 "Warmup 4000 steps" --page 7` |
| Find a note later | `kx notes search warmup` |
| Let your agent use all of this | `kx mcp --notes` (see [MCP guide](mcp.md)) |

`kx read` and `kx compare --full` need pypdf, the same extra as the RAG index:

```bash
pipx inject kinetixai pypdf        # or: pip install "kinetixai[rag]"
```

## Read a paper: `kx read`

Give an arXiv id or link, or the path to a PDF on your machine.

```bash
kx read 1706.03762
kx read https://arxiv.org/abs/2005.11401
kx read ~/papers/my-draft.pdf
```

The first read downloads the open PDF from arxiv.org, extracts its text and
saves it. Later reads are instant and work offline.

```text
Attention Is All You Need
15 pages  ·  6,114 words  ·  22 sections  ·  5 figures  ·  4 tables  ·  40 references
https://arxiv.org/abs/1706.03762

  1 Introduction p. 2
  2 Background p. 2
  3 Model Architecture p. 2
    3.1 Encoder and Decoder Stacks p. 3
    3.2 Attention p. 3
      3.2.1 Scaled Dot-Product Attention p. 4
  ...
```

One view at a time:

| Option | Shows |
|---|---|
| (none) | Title, counts, outline and how many notes you have on it |
| `--outline` | Every section with its number and page |
| `--page 7` or `--page 3-5` | The text of those pages (up to 10) |
| `--section 3.2.1` or `--section Conclusion` | One section, by number or by name |
| `--find "label smoothing"` | Every place the words appear, with the page |
| `--figures` | Figure and table captions, with pages |
| `--refs` | The reference list, with arXiv ids and DOIs found in it |
| `--ask "question"` | The passages that best answer it, plus your notes on the paper |

Other options: `--refresh` reads the PDF again, `--offline` never uses the
network, `--json` prints machine-readable output.

### Ask a question about one paper

```bash
kx read 1706.03762 --ask "what learning rate schedule did they use?"
```

kx finds the best passages by keyword search over the whole paper (and your
notes on it) and shows each with its page. If Ollama is running on this
machine, kx also writes a short answer from those passages only, with every
claim cited to a passage; an answer that cites a passage it was not given,
or none at all, comes with a warning to check it against the passages.
Use `--no-llm` to get the passages alone, `--model NAME` to pick an Ollama
model, and `-k 8` for more passages.

### What the reader can and cannot do

- Section numbers, figures and references come from the PDF's text. Papers with
  unusual layouts (two columns with floating headings, scanned pages) may give
  a shorter outline. The text itself is still searchable.
- Scanned PDFs without a text layer have no text to read. kx says so.
- kx reads at most 60 MiB and 800 pages per PDF, and stops extraction after
  3 minutes (checked after each page).
- `kx read 1706.03762v1` reads the current version: kx keeps one copy per
  paper, not one per version.
- The PDF is read in a separate process that is stopped if it runs too long
  (and, on Linux, uses too much memory), so a damaged or hostile PDF cannot
  hang kx or your agent.
- The paper's text is saved as private files on your machine (see
  [Where things are stored](#where-things-are-stored)).

## Compare papers: `kx compare`

```bash
kx compare 1810.04805 1907.11692
kx compare 1810.04805 1907.11692 2005.11401 --full
```

kx asks KinetixAI's compare service, the same one as the Compare page on the
website. It reads the papers' arXiv abstracts and metadata by fixed rules (no
AI) and returns:

- **Papers**: arXiv id, title, year and the version compared.
- **Datasets** and **Metrics** each abstract names, as a matrix.
- **Comparable results**: numbers for the same dataset, task and metric in more
  than one paper, with the direction (higher or lower is better).
- **Reported by one paper only**: numbers that could not be paired, and why.

Every item keeps the sentence it came from (`--json` shows it). Results are as
reported in each abstract; KinetixAI does not reproduce them, and setups can
differ, so read the evidence before relying on a number.

`--full` adds a full-text look from the papers read on your machine: on which
pages each dataset and metric appears, section, figure, table and reference
counts, code links (GitHub, GitLab, Hugging Face), and whether a paper has a
limitations or ablation section. The first `--full` run reads each PDF, so it
takes longer.

Comparisons are saved, so the same set opens instantly next time and works
with `--offline`. A saved comparison does not expire by itself: `--refresh`
asks the service again.

Only arXiv ids and links are sent to the service. Your notes and PDFs are not.

## Take notes: `kx notes`

```bash
kx notes add 1706.03762 "Warmup 4000 steps, then 1/sqrt(step)" --page 7 --tag training
kx notes add 1706.03762 --kind highlight --quote "We used warmup_steps = 4000." --page 7
kx notes add 1810.04805 "Try this masking rate on our data" --kind todo --tag idea

kx notes list                      # everything
kx notes list 1706.03762           # one paper
kx notes list --tag idea --kind todo
kx notes search warmup schedule    # every word must match
kx notes show n8ed368a9
kx notes edit n8ed368a9 "Warmup 4000 steps" --tag schedule
kx notes rm n8ed368a9
kx notes export -o notes.md        # Markdown, grouped by paper, in page order
kx notes export 1706.03762 -f json
```

```text
  Id          Paper              Page   Kind   Note                                   Tags
 ───────────────────────────────────────────────────────────────────────────────────────────
  n8ed368a9   arxiv:1706.03762   7      note   Warmup 4000 steps, then 1/sqrt(step)   #training
```

A note belongs to a paper: an arXiv id, a DOI (`doi:10.1145/...`), a PDF path,
or a key from your library. It has one kind (`note`, `highlight`, `question`,
`todo`), optional page, quote and tags. On `kx notes add`, `-k` is `--kind`
(on `kx read`, `-k` is the number of passages). Limits: 10,000 characters of text,
2,000 of quote, 20 tags (letters, digits, `-` `_` `.` `/`).

Your notes show up where they help:

- `kx read PAPER` shows how many you have; `kx read PAPER --ask` searches them
  with the paper and labels them "your note, p. N".
- `kx rag index` adds them to your RAG index (see below).

Notes are kept on this machine only. Syncing them with your notes on the
website is planned; today the two are separate.

## Your RAG index now includes what you read

`kx rag index` now also takes:

- **arXiv papers you read with `kx read`**: their full text, so
  `kx rag ask` can answer from whole papers, not only abstracts.
- **Your notes**, one document per paper.

A local PDF you opened with `kx read` is not added on its own; add it to your
library (`kx library add FILE.pdf`) or index its folder (`kx rag index --path`).

Agents never get your notes through `rag_ask`. An agent sees notes only through
the notes tools, and only when you start kx with `--notes`.

## Use it from your agent

`kx mcp` adds three tools for every agent, with nothing of yours involved:

| Tool | What it does |
|---|---|
| `compare_papers` | The comparison above, for 2 to 10 arXiv papers |
| `read_paper` | One part of an arXiv paper: summary, outline, page, section, find, figures or references |
| `ask_paper` | The passages of one arXiv paper that best answer a question, with pages |

Agents can read arXiv papers only, never a file on your machine. Each call
returns at most about 24,000 characters; the agent asks for the next page,
section or `offset` for more. An agent may download at most 25 new papers per
server run, and papers only an agent has read are not added to your RAG index
until you open them yourself with `kx read`.

Notes need a flag, because they are yours:

| Start with | The agent can |
|---|---|
| `kx mcp` | Not see your notes |
| `kx mcp --notes` | Read and search them (`notes_list`, `notes_search`) |
| `kx mcp --notes-write` | Also add notes when you ask it to (`notes_add`) |

Add the flag to your client's config with `kx mcp --config CLIENT --notes --write`
(with any other flags you use, in the same command).
There is no tool to edit or delete notes; do that with `kx notes`.

Example requests to your agent:

- "Read section 3.2 of 1706.03762 and explain multi-head attention with the page numbers."
- "Compare 1810.04805, 1907.11692 and 2005.11401 and tell me which results can really be compared."
- "What did I note about warmup? Then find where the paper explains it."
- "Add a note to 1706.03762 page 7: check the warmup on our data." (needs `--notes-write`)

## Where things are stored

All in kx's data folder (`kx config show` prints it), owner-only (0600 files,
0700 folders):

| What | Where |
|---|---|
| Text read from papers | `reader/` |
| arXiv PDFs | `pdfs/` (shared with your library) |
| Notes | `notes.json` |
| Saved comparisons | `cache/compare-*.json` |

To forget a paper's text, delete its file in `reader/`. To forget saved
comparisons, delete the `cache/compare-*.json` files. `kx cache clear` clears
the KinetixAI feeds only.
