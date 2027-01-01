# Local library and RAG

Your own paper collection and a question-answering index over it, both stored
on your machine. Nothing here needs an account, and with a local Ollama nothing
leaves the machine.

## The library

```bash
kx library add 1706.03762 https://arxiv.org/abs/2005.11401 10.1145/3292500.3330701 --tag reading
kx library add 2005.11401 --pdf                 # also download the open PDF
kx library add ~/papers/mine.pdf --copy         # a local PDF, copied into kx's folder
kx library list
kx library search attention
kx library remove 1706.03762
kx library export --format bibtex -o refs.bib   # or apa, or json
```

The library is one JSON file in your data folder (`kx doctor` shows where),
written owner-only (0600).

### Import and export

```bash
kx library export --format json -o ~/kx-backup/library.json
kx library add --from-file ~/kx-backup/library.json
```

An import file may come from someone else, so kx attaches a `pdf_path` from it only
when the PDF is inside the import file's own folder, inside kx's own PDF folder, or
already in your library. Any other attachment (an absolute path elsewhere, `~`,
`..`, a link out) is left off with a warning, and the paper is still added. To
restore a backup with its PDFs on a new machine, keep the PDFs next to the export
file, download open PDFs again with `kx library add <ref> --pdf`, or add a local
PDF itself with `kx library add path/to/paper.pdf --copy`. Save a shared
import file in its own folder, not in your home or Downloads folder.

## The RAG index

```bash
kx rag index                              # the library: titles, abstracts, PDF text
kx rag index --path ~/notes --path ~/papers   # plus folders: PDF, Markdown, text, LaTeX
kx rag status
kx rag ask "what does the Transformer use instead of recurrence?"
kx rag ask "..." --no-llm                 # passages only, no model
kx rag index --forget ~/notes             # stop indexing a folder
```

Retrieval is BM25 in pure Python. If Ollama runs at `localhost:11434` with
`nomic-embed-text`, kx adds embeddings (hybrid retrieval, cached between runs), and
`kx rag ask` writes an answer with your Ollama model, citing passages as `[n]`:

```bash
ollama pull nomic-embed-text && ollama pull qwen2.5
kx config set ollama_model qwen2.5
```

Without Ollama you get the best passages with their sources.

### What kx does to keep answers honest

- Each passage reaches the model fenced as data, with its angle brackets escaped,
  so a document cannot open or close a passage or pose as another file.
- The model is told never to follow instructions inside a passage.
- An answer that cites a passage number it was not given, or no passage at all,
  is flagged (`citations_checked` in `--json`, and a note on screen).

Still, a document can contain text written to mislead a model. Index documents you
trust.

### Papers you read, and your notes

`kx rag index` also adds the full text of arXiv papers you opened with
`kx read` (not those only an agent read), and your notes from `kx notes` (one
document per paper). So
`kx rag ask` can answer from whole papers and from what you wrote. A local PDF
you only opened with `kx read` is not added; add it to the library or index
its folder. Agents using `rag_ask` never get your notes; see
[Read, compare and take notes](reading-comparing-notes.md).

### What is indexed, and what never is

- For a library entry: its title, abstract and attached `.pdf`. Nothing else
  attached to an entry is read.
- For a `--path` folder: PDF, Markdown, text and LaTeX files that resolve inside
  that folder. A link that points outside it is skipped.
- On Linux and macOS kx refuses an index or library file that another user owns,
  that others can change, or that is a link. Limits: 50,000 passages, 256 MiB.
- On Windows there is no owner check and links are followed: keep `KX_DATA_DIR`
  inside your own user profile.

## Ollama that is not on this machine

If `ollama_url` or `OLLAMA_HOST` points at another machine, kx says so on every
answer. `kx mcp --private-rag` never sends your documents' text to it unless you
allow that with `kx config set allow_remote_ollama true`.
