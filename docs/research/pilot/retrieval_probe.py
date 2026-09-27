"""Throwaway pilot probe (wayfinder ticket "Pilot: do shortlisted datasets give retrieval spread and headroom?").

Retrieval half: BM25 + four embedding models, exact search over each dataset's full corpus.
Writes per-trial retrieval metrics and embedding timings to ./out/. Not harness code.
"""
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
N_QUERIES = 1000
SEED = 0
CHUNK_WORDS = 250
TOPK = 100
torch.set_num_threads(12)

EMBEDDING_MODELS = [
    # key, HF id, query prompt, document prompt
    ("minilm-l6", "sentence-transformers/all-MiniLM-L6-v2", "", ""),
    ("bge-small", "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
    ("granite-r2", "ibm-granite/granite-embedding-small-english-r2", "", ""),
    ("bge-base", "BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
    ("qwen3-0.6b", "Qwen/Qwen3-Embedding-0.6B",
     "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:", ""),
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def h(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- datasets

def load_repliqa():
    from datasets import load_dataset
    ds = load_dataset("ServiceNow/repliqa", split="repliqa_4")
    docs = {}
    for r in ds:
        docs.setdefault(r["document_id"], r["document_extracted"])
    chunks, doc_chunks = [], {}
    for did, text in docs.items():
        words = text.split()
        ids = []
        for i in range(0, len(words), CHUNK_WORDS):
            cid = f"{did}#{i // CHUNK_WORDS}"
            chunks.append((cid, " ".join(words[i:i + CHUNK_WORDS])))
            ids.append(cid)
        doc_chunks[did] = ids
    chunk_text = dict(chunks)
    queries = []
    for r in ds:
        la, ans = (r["long_answer"] or "").strip(), (r["answer"] or "").strip()
        if not la or la == "NA" or ans == "The answer is not found in the document.":
            continue
        la_tokens = set(la.lower().split())
        scored = []
        for cid in doc_chunks[r["document_id"]]:
            ct = set(chunk_text[cid].lower().split())
            scored.append((len(la_tokens & ct) / max(1, len(la_tokens)), cid))
        best = max(scored)[0]
        gold = [cid for s, cid in scored if s >= 0.5 or s == best]
        queries.append({"qid": r["question_id"], "query": r["question"], "answers": [ans],
                        "long_answer": la, "gold": gold, "match": best})
    return chunks, queries


def load_mirage():
    from datasets import load_dataset
    ds = load_dataset("nlpai-lab/mirage", split="train")
    by_hash, chunks, queries = {}, [], []
    for r in ds:
        gold = []
        pool = r["doc_pool"]
        for j, (text, sup) in enumerate(zip(pool["doc_chunk"], pool["support"])):
            k = h(text)
            if k not in by_hash:
                by_hash[k] = f"m{len(by_hash)}"
                chunks.append((by_hash[k], text))
            if sup:
                gold.append(by_hash[k])
        if not gold:
            continue
        queries.append({"qid": r["query_id"], "query": r["query"], "answers": list(r["answer"]),
                        "source": r["source"], "gold": gold,
                        "oracle": r["oracle"]["doc_chunk"]})
    return chunks, queries


# ---------------------------------------------------------------- metrics

def metrics(ranked_ids, gold):
    gold = set(gold)
    first = next((i + 1 for i, c in enumerate(ranked_ids) if c in gold), None)
    dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(ranked_ids[:10]) if c in gold)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 10)))
    return {
        "first_gold_rank": first,
        "hit@5": float(first is not None and first <= 5),
        "mrr@10": (1 / first) if first and first <= 10 else 0.0,
        "ndcg@10": dcg / idcg if idcg else 0.0,
    }


# ---------------------------------------------------------------- retrievers

def run_bm25(chunks, queries):
    import bm25s
    import Stemmer
    stem = Stemmer.Stemmer("english")
    ids = [c for c, _ in chunks]
    t0 = time.time()
    corpus_tok = bm25s.tokenize([t for _, t in chunks], stopwords="en", stemmer=stem, show_progress=False)
    ret = bm25s.BM25(method="lucene", k1=0.9, b=0.4)
    ret.index(corpus_tok, show_progress=False)
    q_tok = bm25s.tokenize([q["query"] for q in queries], stopwords="en", stemmer=stem, show_progress=False)
    res, _ = ret.retrieve(q_tok, k=TOPK, show_progress=False)
    return [[ids[i] for i in row] for row in res], time.time() - t0


def run_dense(key, hf_id, qp, dp, chunks, queries, ds_name):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(hf_id, device="cpu")
    if model.max_seq_length is None or model.max_seq_length > 512:
        model.max_seq_length = 512
    cache = OUT / f"emb_{ds_name}_{key}.npy"
    t0 = time.time()
    if cache.exists():
        doc = np.load(cache)
        embed_s = None
    else:
        texts = [dp + t for _, t in chunks]
        parts = []
        for s in range(0, len(texts), 512):
            parts.append(model.encode(texts[s:s + 512], batch_size=32, normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=False))
            log(f"  {key} {ds_name}: {s + len(parts[-1])}/{len(texts)} chunks, {time.time() - t0:.0f}s")
        doc = np.concatenate(parts)
        embed_s = time.time() - t0
        np.save(cache, doc.astype(np.float32))
    qv = model.encode([qp + q["query"] for q in queries], batch_size=64, normalize_embeddings=True,
                      convert_to_numpy=True, show_progress_bar=False)
    scores = torch.from_numpy(qv) @ torch.from_numpy(doc).T  # exact search
    top = torch.topk(scores, TOPK, dim=1).indices.numpy()
    ids = [c for c, _ in chunks]
    return [[ids[i] for i in row] for row in top], embed_s, model.max_seq_length


def main():
    rng = random.Random(SEED)
    datasets = {"repliqa4": load_repliqa, "mirage": load_mirage}
    only = sys.argv[1:]
    timings = json.loads((OUT / "timings.json").read_text()) if (OUT / "timings.json").exists() else {}
    for name, loader in datasets.items():
        log("loading", name)
        chunks, queries = loader()
        sample = rng.sample(queries, min(N_QUERIES, len(queries)))
        (OUT / f"queries_{name}.json").write_text(json.dumps(sample), encoding="utf-8")
        (OUT / f"chunks_{name}.json").write_text(json.dumps(chunks), encoding="utf-8")
        log(name, "corpus", len(chunks), "chunks;", len(queries), "answerable queries; sampled", len(sample))
        retrievers = [("bm25", None, None, None)] + EMBEDDING_MODELS
        for key, hf_id, qp, dp in retrievers:
            if only and f"{name}:{key}" not in only and key not in only:
                continue
            out_file = OUT / f"ranks_{name}_{key}.jsonl"
            if out_file.exists():
                log("skip", name, key, "(done)")
                continue
            log("run", name, key)
            if key == "bm25":
                ranked, secs = run_bm25(chunks, sample)
                timings[f"{name}/{key}"] = {"index_and_search_s": round(secs, 1)}
            else:
                ranked, embed_s, msl = run_dense(key, hf_id, qp, dp, chunks, sample, name)
                if embed_s is not None:
                    timings[f"{name}/{key}"] = {"embed_corpus_s": round(embed_s, 1), "chunks": len(chunks),
                                                "chunks_per_s": round(len(chunks) / embed_s, 1),
                                                "max_seq_length": msl}
            with out_file.open("w", encoding="utf-8") as f:
                for q, r in zip(sample, ranked):
                    f.write(json.dumps({"qid": q["qid"], "top10": r[:10], **metrics(r, q["gold"])}) + "\n")
            (OUT / "timings.json").write_text(json.dumps(timings, indent=1))
            log("done", name, key, timings.get(f"{name}/{key}"))


if __name__ == "__main__":
    main()
