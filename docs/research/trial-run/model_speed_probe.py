"""Can newer embedding models run on this CPU fast enough for the roster? Loads each candidate with
sentence-transformers at max length 512, embeds the same RepLiQA chunks, and projects the time for the
full corpora (RepLiQA 15,660 chunks, MIRAGE 36,864).

    $env:ARENA_DATA_DIR="data/trial-run"; python docs/research/trial-run/model_speed_probe.py > docs/research/trial-run/model-speed.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

N_CHUNKS = 64
CANDIDATES = [
    ("bge-base (roster, reference)", "BAAI/bge-base-en-v1.5", {}),
    ("Qwen3-Embedding-0.6B (roster)", "Qwen/Qwen3-Embedding-0.6B", {}),
    ("granite-embedding-small-english-r2", "ibm-granite/granite-embedding-small-english-r2", {}),
    ("granite-embedding-english-r2", "ibm-granite/granite-embedding-english-r2", {}),
    ("harrier-oss-v1-270m", "microsoft/harrier-oss-v1-270m", {}),
    ("embeddinggemma-300m", "google/embeddinggemma-300m", {}),
    ("snowflake-arctic-embed-m-v2.0", "Snowflake/snowflake-arctic-embed-m-v2.0", {"trust_remote_code": True}),
    ("jina-embeddings-v5-text-small", "jinaai/jina-embeddings-v5-text-small", {"trust_remote_code": True}),
]

root = Path(__file__).resolve().parents[3]
corpus = root / "data" / "trial-run" / "repliqa" / "corpus.jsonl"
texts = [json.loads(line)["text"] for line in corpus.read_text(encoding="utf-8").splitlines()[:N_CHUNKS]]

from sentence_transformers import SentenceTransformer  # noqa: E402

print(f"# Embedding speed of roster candidates on this CPU\n\n{N_CHUNKS} RepLiQA chunks (250 words each), "
      "max length 512, batch 16, fp32, torch CPU build.\n")
print("| model | parameters | chunks/s | RepLiQA corpus (15,660) | MIRAGE corpus (36,864) | note |\n|---|---|---|---|---|---|")
for name, hf_id, kwargs in CANDIDATES:
    try:
        t0 = time.time()
        model = SentenceTransformer(hf_id, device="cpu", **kwargs)
        load_s = time.time() - t0
        model.max_seq_length = 512
        model.encode(texts[:4], batch_size=4)
        t0 = time.time()
        model.encode(texts, batch_size=16, normalize_embeddings=True)
        rate = N_CHUNKS / (time.time() - t0)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        hours = lambda n: f"{n / rate / 3600:.1f} h"
        print(f"| {name} | {params:.0f}M | {rate:.1f} | {hours(15660)} | {hours(36864)} | loaded in {load_s:.0f} s |", flush=True)
        del model
    except Exception as e:
        print(f"| {name} | | | | | failed: {type(e).__name__}: {str(e).splitlines()[0][:120]} |", flush=True)
