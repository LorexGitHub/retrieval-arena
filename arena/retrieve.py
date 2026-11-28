"""Stage `retrieve`: rank the corpus for every query under every retriever condition (spec §2, §10).

Embedding models: embed the corpus once per model (cached by model spec + corpus hash), then
exact search by dot product over L2-normalised vectors. Ties: higher score first, then chunk id.
BM25: bm25s in Lucene mode.

Writes data/main/<dataset>/runs/<condition>.jsonl  {"qid", "ids": [top N], "scores": [top N]}
       data/main/<dataset>/runs/<condition>.meta.json
"""
from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from . import config
from .config import EmbeddingSpec
from .datasets import Dataset
from .io import read_jsonl, sha, write_jsonl


class Encoder(Protocol):
    max_seq_length: int | None  # tokens the model reads, None = every token; part of the cache key

    def encode(self, texts: list[str], *, is_query: bool) -> np.ndarray: ...


def load_sentence_transformer(spec: EmbeddingSpec, device: str = "cpu"):
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
    hub = {"revision": spec.revision, "trust_remote_code": spec.trust_remote_code}
    if not spec.code_revision:
        dtype = {"model_kwargs": {"dtype": spec.dtype}} if spec.dtype else {}
        return SentenceTransformer(spec.hf_id, device=device, **hub, **dtype)
    # SentenceTransformer(hf_id, model_kwargs=...) pops code_revision before it builds the Transformer
    # module (sentence-transformers 5.7, base/model.py _load_module_class_from_ref), so the remote
    # modeling code would come from main. Building the modules of nomic's modules.json here keeps the pin.
    pin = {"code_revision": spec.code_revision}
    modules = [Transformer.load(spec.hf_id, model_kwargs=dict(pin), config_kwargs=dict(pin),
                                processor_kwargs=dict(pin), **hub),
               Pooling.load(spec.hf_id, subfolder="1_Pooling", revision=spec.revision)]
    return SentenceTransformer(modules=modules, device=device)


class SentenceTransformerEncoder:
    """The reference implementation for every roster entry."""

    def __init__(self, spec: EmbeddingSpec, device: str = "cpu", batch_size: int = 32):
        self.spec = spec
        self.batch_size = batch_size
        self.model = load_sentence_transformer(spec, device)
        if spec.max_len:
            self.model.max_seq_length = spec.max_len
        elif self.model.max_seq_length is None or config.MAX_SEQ_LENGTH < self.model.max_seq_length < math.inf:
            self.model.max_seq_length = config.MAX_SEQ_LENGTH
        # a StaticEmbedding reads every token (max_seq_length inf, no setter); there is nothing to cap

    @property
    def max_seq_length(self) -> int | None:
        return None if self.model.max_seq_length == math.inf else self.model.max_seq_length

    def info(self) -> dict:
        return {"hf_id": self.spec.hf_id, "revision": self.spec.revision,
                "dimension": self.model.get_sentence_embedding_dimension(), "max_seq_length": self.max_seq_length,
                "n_parameters": sum(p.numel() for p in self.model.parameters())}

    def encode(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        prompt = self.spec.query_prompt if is_query else self.spec.doc_prompt
        vecs = self.model.encode([prompt + t for t in texts], batch_size=self.batch_size,
                                 normalize_embeddings=False, convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)  # in float32: a 16-bit model's own norm is off


CHECK_CHUNK = " ".join(("The committee approved the budget for the new library after a long debate about "
                        "opening hours, staff and the cost of heating the old building in winter. " * 10
                        ).split()[:config.CHUNK_WORDS])  # as long as a RepLiQA window


def load_and_encode(spec: EmbeddingSpec, load=SentenceTransformerEncoder, n_chunks: int = 8,
                    probes: list[str] = ()) -> dict:
    """Board step 6: load the model, encode `n_chunks` chunks of 250 words, report what it really uses.
    `probe_vectors` holds the encoded `probes`, for the duplicate guard (geometry.duplicates)."""
    out = {"key": spec.key, "ok": False, "max_seq_length": None, "dimension": None, "seconds_per_chunk": None,
           "probe_vectors": None, "error": None}
    try:
        encoder = load(spec)
        encoder.encode([CHECK_CHUNK], is_query=True)  # warm-up, so the timing leaves out first-call setup
        t = time.perf_counter()
        vecs = encoder.encode([CHECK_CHUNK] * n_chunks, is_query=False)
        out["seconds_per_chunk"] = (time.perf_counter() - t) / n_chunks
        if probes:
            out["probe_vectors"] = encoder.encode(list(probes), is_query=False)
    except Exception as e:  # noqa: BLE001 -- the check reports any failure to load or encode
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    out["max_seq_length"], out["dimension"] = encoder.max_seq_length, vecs.shape[1]
    if len(vecs) != n_chunks:
        out["error"] = f"{len(vecs)} vectors for {n_chunks} chunks"
    elif not np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-3):
        out["error"] = "vectors are not unit length"
    out["ok"] = out["error"] is None
    return out


def rank_exact(query_vecs: np.ndarray, doc_vecs: np.ndarray, doc_ids: list[str], top_n: int,
               block: int = 256) -> list[tuple[list[str], list[float]]]:
    """Exact top-n by dot product; ties broken by chunk id (Lin & Yang, SIGIR 2019)."""
    top_n = min(top_n, len(doc_ids))
    id_order = np.argsort(np.array(doc_ids, dtype=object), kind="stable")  # position -> rank of id
    id_rank = np.empty(len(doc_ids), dtype=np.int64)
    id_rank[id_order] = np.arange(len(doc_ids))
    out = []
    for s in range(0, len(query_vecs), block):
        scores = query_vecs[s:s + block] @ doc_vecs.T
        for row in scores:
            # candidate set: everything scoring >= the n-th best score (keeps all ties at the boundary)
            if top_n < len(row):
                thresh = np.partition(row, -top_n)[-top_n]
                cand = np.nonzero(row >= thresh)[0]
            else:
                cand = np.arange(len(row))
            order = np.lexsort((id_rank[cand], -row[cand]))[:top_n]
            idx = cand[order]
            out.append(([doc_ids[i] for i in idx], [float(row[i]) for i in idx]))
    return out


def vector_cache(dataset: str, key: str, fingerprint: str, corpus_hash: str) -> Path:
    """Where a model's corpus vectors live; a run's meta.json holds the fingerprint (`spec`) and corpus hash."""
    return config.CACHE_DIR / dataset / f"{key}-{sha(fingerprint + '|' + corpus_hash, 20)}.npy"


def corpus_embeddings(encoder: Encoder, spec: EmbeddingSpec, ds: Dataset, log=print) -> tuple[np.ndarray, dict]:
    cache = vector_cache(ds.name, spec.key, spec.fingerprint(encoder.max_seq_length), ds.corpus_hash())
    timing = cache.with_suffix(".timing.json")  # throughput of the run that filled the cache
    if cache.exists():
        log(f"  {spec.key}: corpus vectors from cache")
        info = json.loads(timing.read_text()) if timing.exists() else {"embed_seconds": None}
        return np.load(cache), {**info, "cache": str(cache), "from_cache": True}
    cache.parent.mkdir(parents=True, exist_ok=True)
    texts = [c["text"] for c in ds.chunks]
    t0, parts, step = time.time(), [], 1024
    for s in range(0, len(texts), step):
        parts.append(encoder.encode(texts[s:s + step], is_query=False))
        done = s + len(parts[-1])
        rate = done / max(1e-9, time.time() - t0)
        log(f"  {spec.key}: {done}/{len(texts)} chunks, {rate:.1f}/s, eta {(len(texts) - done) / max(rate, 1e-9) / 60:.0f} min")
    vecs = np.concatenate(parts).astype(np.float32)
    secs = time.time() - t0
    info = {"embed_seconds": round(secs, 1), "chunks_per_second": round(len(texts) / max(secs, 1e-9), 2),
            "embed_host": platform.node()}
    np.save(cache, vecs)
    timing.write_text(json.dumps(info, indent=1))
    return vecs, {**info, "cache": str(cache), "from_cache": False}


def ranks_every_query(out: Path, ds: Dataset) -> bool:
    """A run file is done only if it ranks the whole sample, which may have grown since (spec amendments §7.1)."""
    return out.exists() and {r["qid"] for r in read_jsonl(out)} >= {q["qid"] for q in ds.queries}


def run_embedding(ds: Dataset, spec: EmbeddingSpec, encoder: Encoder | None = None, log=print) -> Path:
    out = config.dataset_dir(ds.name) / "runs" / f"{spec.key}.jsonl"
    if ranks_every_query(out, ds):
        log(f"skip {spec.key} (done)")
        return out
    encoder = encoder or SentenceTransformerEncoder(spec)
    doc_vecs, emb_info = corpus_embeddings(encoder, spec, ds, log)
    qv = encoder.encode([q["query"] for q in ds.queries], is_query=True)
    ranked = rank_exact(qv, doc_vecs, [c["id"] for c in ds.chunks], config.TOP_N)
    write_jsonl(out, ({"qid": q["qid"], "ids": ids, "scores": [round(s, 6) for s in sc]}
                      for q, (ids, sc) in zip(ds.queries, ranked)))
    meta = {"condition": spec.key, "kind": config.condition_kind(spec.key),
            "spec": spec.fingerprint(encoder.max_seq_length), **emb_info,
            "corpus_hash": ds.corpus_hash(), "host": platform.node()}
    if hasattr(encoder, "info"):
        meta.update(encoder.info())
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    log(f"done {spec.key}")
    return out


def run_bm25(ds: Dataset, log=print) -> Path:
    import bm25s
    import Stemmer
    out = config.dataset_dir(ds.name) / "runs" / f"{config.BM25_KEY}.jsonl"
    if ranks_every_query(out, ds):
        log("skip bm25 (done)")
        return out
    p = config.BM25
    stem = Stemmer.Stemmer(p["stemmer"])
    ids = [c["id"] for c in ds.chunks]
    corpus_tok = bm25s.tokenize([c["text"] for c in ds.chunks], stopwords=p["stopwords"], stemmer=stem,
                                show_progress=False)
    model = bm25s.BM25(method=p["method"], k1=p["k1"], b=p["b"])
    model.index(corpus_tok, show_progress=False)
    q_tok = bm25s.tokenize([q["query"] for q in ds.queries], stopwords=p["stopwords"], stemmer=stem,
                           show_progress=False)
    n = min(config.TOP_N, len(ids))
    # retrieve a little deeper, then re-sort so ties are broken by chunk id like the dense path
    deep = min(len(ids), n + 50)
    res, scores = model.retrieve(q_tok, k=deep, show_progress=False)
    rows = []
    for q, r, s in zip(ds.queries, res, scores):
        pairs = sorted(((float(sc), ids[i]) for i, sc in zip(r, s)), key=lambda t: (-t[0], t[1]))[:n]
        rows.append({"qid": q["qid"], "ids": [c for _, c in pairs], "scores": [round(sc, 6) for sc, _ in pairs]})
    write_jsonl(out, rows)
    out.with_suffix(".meta.json").write_text(json.dumps({"condition": "bm25", "kind": "bm25", **p,
                                                         "bm25s_version": bm25s.__version__,
                                                         "corpus_hash": ds.corpus_hash()}, indent=1))
    log("done bm25")
    return out


def load_runs(dataset: str) -> dict[str, dict[str, dict]]:
    """{condition: {qid: {"ids", "scores"}}} for every finished retriever condition."""
    runs_dir = config.dataset_dir(dataset) / "runs"
    out = {}
    for f in sorted(runs_dir.glob("*.jsonl")):
        out[f.stem] = {r["qid"]: r for r in read_jsonl(f)}
    return out
