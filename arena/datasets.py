"""Stage `corpus`: build the corpus and the query sample for a dataset (spec §1).

Writes  data/v2/<dataset>/corpus.jsonl   {"id", "text"}
        data/v2/<dataset>/queries.jsonl  {"qid", "query", "answers", "gold", ...}
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from . import config
from .io import read_jsonl, sha, write_jsonl

UNANSWERABLE = "The answer is not found in the document."
UNANSWERABLE_PREFIX = "The document does not"  # e.g. "The document does not provide the specific name ..."


@dataclass
class Dataset:
    name: str
    chunks: list[dict]   # {"id", "text"}
    queries: list[dict]  # {"qid", "query", "answers": [str], "gold": [chunk id], ...}

    def corpus_hash(self) -> str:
        h = sha("".join(c["id"] + "\x00" + c["text"] + "\x01" for c in self.chunks), 32)
        return h


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower()))


def chunk_document(doc_id: str, text: str, words_per_chunk: int = config.CHUNK_WORDS) -> list[dict]:
    words = text.split()
    return [{"id": f"{doc_id}#{i // words_per_chunk}", "text": " ".join(words[i:i + words_per_chunk])}
            for i in range(0, len(words), words_per_chunk)]


def gold_by_coverage(long_answer: str, candidates: list[dict], threshold: float = 0.5) -> tuple[list[str], float]:
    """Gold chunks = candidates covering >= threshold of the long-answer tokens; if none does,
    the single best-covering candidate (spec §1), the earliest window on a tie."""
    la = _tokens(long_answer)
    if not la or not candidates:
        return [], 0.0
    scored = [(len(la & _tokens(c["text"])) / len(la), c["id"]) for c in candidates]
    best = max(s for s, _ in scored)
    gold = [cid for s, cid in scored if s >= threshold]
    if not gold:
        gold = [next(cid for s, cid in scored if s == best)]
    return gold, best


def build_repliqa(rows) -> Dataset:
    """rows: iterable of RepLiQA records (dicts with the HF field names)."""
    rows = list(rows)
    docs: dict[str, str] = {}
    for r in rows:
        docs.setdefault(r["document_id"], r["document_extracted"])
    chunks, by_doc = [], {}
    for did, text in docs.items():
        cs = chunk_document(did, text)
        chunks.extend(cs)
        by_doc[did] = cs
    queries = []
    for r in rows:
        la = (r.get("long_answer") or "").strip()
        ans = (r.get("answer") or "").strip()
        if not la or la == "NA" or not ans or ans == UNANSWERABLE or ans.startswith(UNANSWERABLE_PREFIX):
            continue
        gold, cover = gold_by_coverage(la, by_doc[r["document_id"]])
        if not gold:
            continue
        queries.append({"qid": r["question_id"], "query": r["question"], "answers": [ans],
                        "long_answer": la, "gold": gold, "gold_coverage": round(cover, 3),
                        "document_id": r["document_id"], "topic": r.get("document_topic")})
    return Dataset("repliqa", chunks, queries)


def build_mirage(rows) -> Dataset:
    chunks: list[dict] = []
    by_text: dict[str, str] = {}
    queries: list[dict] = []
    for r in rows:
        pool = r["doc_pool"]
        gold = []
        for text, sup in zip(pool["doc_chunk"], pool["support"]):
            key = sha(text, 24)
            if key not in by_text:
                by_text[key] = f"m{len(by_text)}"
                chunks.append({"id": by_text[key], "text": text})
            if sup and by_text[key] not in gold:
                gold.append(by_text[key])
        answers = [a for a in (r["answer"] if isinstance(r["answer"], list) else [r["answer"]]) if a and a.strip()]
        if not gold or not answers:
            continue
        queries.append({"qid": str(r["query_id"]), "query": r["query"], "answers": answers,
                        "gold": gold, "source": r.get("source")})
    return Dataset("mirage", chunks, queries)


def load_hf(name: str) -> Dataset:
    from datasets import load_dataset  # heavy import, only here
    builders = {"repliqa": build_repliqa, "mirage": build_mirage}
    if name not in builders:
        raise ValueError(f"unknown dataset {name!r} ({' | '.join(builders)})")
    src = config.DATASETS[name]
    return builders[name](load_dataset(src.hf_id, split=src.split, revision=src.revision))


def sample_queries(queries: list[dict], n: int, seed: int = config.SAMPLE_SEED) -> list[dict]:
    ordered = sorted(queries, key=lambda q: q["qid"])
    if n >= len(ordered):
        return ordered
    return sorted(random.Random(seed).sample(ordered, n), key=lambda q: q["qid"])


def save(ds: Dataset, n_queries: int = config.N_QUERIES) -> dict:
    d = config.dataset_dir(ds.name)
    sample = sample_queries(ds.queries, n_queries)
    write_jsonl(d / "corpus.jsonl", ds.chunks)
    write_jsonl(d / "queries.jsonl", sample)
    n_gold = [len(q["gold"]) for q in sample]
    info = {"dataset": ds.name, "chunks": len(ds.chunks), "answerable_queries": len(ds.queries),
            "sampled_queries": len(sample), "mean_gold_per_query": round(sum(n_gold) / max(1, len(n_gold)), 3),
            "corpus_hash": ds.corpus_hash()}
    return info


def load(name: str) -> Dataset:
    d = config.dataset_dir(name)
    chunks = list(read_jsonl(d / "corpus.jsonl"))
    queries = list(read_jsonl(d / "queries.jsonl"))
    if not chunks or not queries:
        raise FileNotFoundError(f"run `python -m arena corpus --dataset {name}` first")
    return Dataset(name, chunks, queries)
