#!/usr/bin/env python3
"""Benchmark the opt-in local Ministral adapter on public or synthetic papers.

Run on a machine with Ollama and a pinned Ministral 3 model (see
docs/local-models.md). Nothing is sent anywhere but the local Ollama.

    python scripts/bench_local_models.py --model ministral-3-3b \
        --ollama-name ministral-3:3b --digest <sha256> --papers bench.json --out results.jsonl

bench.json: a list of {"id", "version", "title", "abstract", "area"(optional)}.
For each paper it runs explain and classify, and compare on consecutive pairs,
and records: ok/refused, refusal reason, latency (s), area match (if "area"
is given), quotes checked, and Ollama's reported model memory (/api/ps).
Citation accuracy = share of answers whose every quote is verbatim in the
source (answers that fail this are refused by the adapter, so it is reported
as the refusal rate for that reason).
"""
from __future__ import annotations

import argparse
import json
import time

import httpx

from kinetixai import local_models as lm


def model_memory(url: str) -> int | None:
    try:
        r = httpx.get(url.rstrip("/") + "/api/ps", timeout=5, trust_env=False)
        ms = r.json().get("models") or []
        return max((int(m.get("size", 0)) for m in ms), default=None)
    except Exception:
        return None


def run(fn, *a, **k):
    t = time.monotonic()
    try:
        out = fn(*a, **k)
        return {"ok": True, "latency_s": round(time.monotonic() - t, 2), "out": out}
    except lm.LocalModelError as e:
        return {"ok": False, "latency_s": round(time.monotonic() - t, 2), "reason": str(e)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(lm.LOCAL_MODELS))
    ap.add_argument("--ollama-name", required=True)
    ap.add_argument("--digest", required=True)
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--papers", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = {"ollama_url": a.ollama_url, "allow_remote_ollama": False,
           "local_models": {a.model: {"ollama_name": a.ollama_name, "digest": a.digest}}}
    papers = json.load(open(a.papers, encoding="utf-8"))
    with open(a.out, "w", encoding="utf-8") as f:
        for p in papers:
            for task, res in (("explain", run(lm.explain, p, a.model, cfg=cfg)),
                              ("classify", run(lm.classify, p, a.model, cfg=cfg))):
                rec = {"task": task, "paper": p["id"], **res, "model_bytes": model_memory(a.ollama_url)}
                if task == "classify" and res["ok"] and p.get("area"):
                    rec["area_match"] = res["out"]["area"] == p["area"]
                f.write(json.dumps(rec) + "\n")
        for x, y in zip(papers[::2], papers[1::2]):
            res = run(lm.compare, [x, y], a.model, cfg=cfg)
            f.write(json.dumps({"task": "compare", "papers": [x["id"], y["id"]], **res,
                                "model_bytes": model_memory(a.ollama_url)}) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
