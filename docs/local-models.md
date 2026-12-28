# Local models (opt-in): Ministral 3 through Ollama

Status: draft. Off by default. Nothing changes for anyone who does not opt in.

## What it does

`kinetixai.local_models` runs three research tasks on your own machine with a Ministral 3 model served by Ollama:

| Task | Input | Output |
|---|---|---|
| `explain` | one paper's id, version, title and abstract | a short summary and 1 to 5 key points, each with an exact quote |
| `classify` | one paper and a fixed list of areas | one area, a confidence and an exact quote |
| `compare` | 2 to 4 papers | one stated claim per paper, each with an exact quote from that paper |

## Guarantees

- **Local only.** Requests go only to the configured Ollama address. A non-local address needs `allow_remote_ollama`, as for `kx rag`. There is no hosted fallback: if local inference is unavailable, the call fails and nothing is sent anywhere else.
- **Pinned version.** A model is used only when its Ollama name and sha256 digest are pinned and the installed digest matches.
- **Checked answers.** Every answer must be valid JSON in the task's shape. Every quote must appear verbatim in that paper's own text. Paper ids and areas must come from the input. Anything else is refused, so an instruction hidden in a paper's text cannot produce an accepted answer with an invented quote.
- **Bounded.** Each request uses a context of 8,192 tokens and at most 512 answer tokens. Source text is limited to 6,000 characters per paper and up to 4 papers. Each request has a 180 s total deadline and a 120 s read timeout, and answers are capped at 64 MiB while streaming. Sampling is deterministic (temperature 0, seed 0).
- **No ranking.** `compare` states each paper's own claim. It does not say which paper is better.

## Models

| Key | Weights | Version | Licence |
|---|---|---|---|
| `ministral-3-3b` | mistralai/Ministral-3-3B-Instruct-2512 | 25.12 | Apache 2.0 |
| `ministral-3-8b` | mistralai/Ministral-3-8B-Instruct-2512 | 25.12 | Apache 2.0 |

Mistral AI releases these weights under the Apache License 2.0 (https://docs.mistral.ai/models/ministral-3-3b, https://docs.mistral.ai/models/ministral-3-8b, https://mistral.ai/news/mistral-3). KinetixAI does not ship the weights.

## Hardware

Not measured yet. The benchmark below records it. Mistral's model pages list approximate GPU memory at full 256K context, which is far above what this adapter uses: about 43 GB (bf16) down to 11 GB (fp4) for 3B, and 67 down to 17 GB for 8B. The adapter caps the context at 8,192 tokens, so a 4-bit 3B model is expected to fit a 16 GB laptop and 8B a larger one. Treat these as expectations until the benchmark has measured them.

## Tutorial

1. Install Ollama and pull a Ministral 3 instruct model. Use the tag Ollama's library lists for Ministral 3, or import the GGUF of the weights above.
2. Read the installed digest: `curl -s http://127.0.0.1:11434/api/tags`.
3. Pin it (Python API in this draft):

   ```python
   from kinetixai import local_models as lm
   cfg = {"ollama_url": "http://127.0.0.1:11434", "allow_remote_ollama": False,
          "local_models": {"ministral-3-3b": {"ollama_name": "<your tag>", "digest": "<sha256 from step 2>"}}}
   paper = {"id": "arxiv:1706.03762", "version": "v7", "title": "Attention Is All You Need", "abstract": "<abstract text>"}
   print(lm.classify(paper, "ministral-3-3b", cfg=cfg))
   ```

4. Benchmark: `python scripts/bench_local_models.py --model ministral-3-3b --ollama-name <tag> --digest <sha256> --papers bench.json --out results.jsonl`

## Not done in this draft

- No CLI command or settings key yet. Pins are passed in code, and the settings file does not store `local_models` yet.
- No benchmark results: the build machine could not download weights and had no Ollama.
- The KinetixAI website is unchanged. Its model gateway runs on Cloudflare Workers and cannot reach a model on your machine.
