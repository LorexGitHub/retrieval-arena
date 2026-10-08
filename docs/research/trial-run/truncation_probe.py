"""Does the native max_seq_length of the small sentence-transformers models cost retrieval quality?

arena/retrieve.py only lowers max_seq_length to 512, so all-MiniLM-L6/L12 and mpnet keep their
shorter native limits although spec-v2.md:34 says 512. This re-embeds the corpus at 512 for the
given models and compares Hit@5 / MRR@5 with the harness's own run on the same queries.

    $env:ARENA_DATA_DIR="data/v2-trial"; python docs/research/trial-run/truncation_probe.py repliqa minilm-l12,minilm-l6
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from arena import config, datasets, metrics, retrieve  # noqa: E402
from arena.io import read_jsonl  # noqa: E402

dataset = sys.argv[1] if len(sys.argv) > 1 else "repliqa"
keys = (sys.argv[2] if len(sys.argv) > 2 else "minilm-l12,minilm-l6").split(",")
ds = datasets.load(dataset)
cache_dir = config.DATA_DIR / "probe-cache" / dataset
cache_dir.mkdir(parents=True, exist_ok=True)


def scores(ranked_by_qid: dict[str, list[str]]) -> dict[str, float]:
    rows = [metrics.retrieval_metrics(ranked_by_qid[q["qid"]], q["gold"], 5) for q in ds.queries]
    return {m: float(np.mean([r[m] for r in rows])) for m in ("hit@5", "mrr@5")}


print(f"# Truncation probe: {dataset}, {len(ds.queries)} queries, {len(ds.chunks)} chunks\n")
print("| model | native max_seq_length | chunks longer than native limit | Hit@5 native | Hit@5 at 512 | MRR@5 native | MRR@5 at 512 |")
print("|---|---|---|---|---|---|---|")
for key in keys:
    spec = config.roster([key])[0]
    enc = retrieve.SentenceTransformerEncoder(spec)
    native = enc.model.max_seq_length
    lengths = np.array([len(ids) for ids in enc.model.tokenizer([c["text"] for c in ds.chunks], add_special_tokens=True)["input_ids"]])
    longer = float(np.mean(lengths > native))

    harness = {r["qid"]: r["ids"] for r in read_jsonl(config.dataset_dir(dataset) / "runs" / f"{key}.jsonl")}

    enc.model.max_seq_length = 512
    cache = cache_dir / f"{key}-512-{ds.corpus_hash()}.npy"
    if cache.exists():
        doc_vecs = np.load(cache)
    else:
        doc_vecs = np.concatenate([enc.encode([c["text"] for c in ds.chunks[s:s + 1024]], is_query=False)
                                   for s in range(0, len(ds.chunks), 1024)])
        np.save(cache, doc_vecs)
    qv = enc.encode([q["query"] for q in ds.queries], is_query=True)
    ranked = retrieve.rank_exact(qv, doc_vecs, [c["id"] for c in ds.chunks], 10)
    long_run = {q["qid"]: ids for q, (ids, _) in zip(ds.queries, ranked)}

    a, b = scores(harness), scores(long_run)
    print(f"| {key} | {native} | {longer:.1%} (median {int(np.median(lengths))} tokens) | {a['hit@5']:.3f} | {b['hit@5']:.3f} | {a['mrr@5']:.3f} | {b['mrr@5']:.3f} |")
    print(json.dumps({"model": key, "native": native, "hit5": [a["hit@5"], b["hit@5"]], "mrr5": [a["mrr@5"], b["mrr@5"]]}), file=sys.stderr)
