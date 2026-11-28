"""Stage `corpus`: build the corpus and the query sample for a dataset (spec §1).

Writes  data/main/<dataset>/corpus.jsonl   {"id", "text"}
        data/main/<dataset>/queries.jsonl  {"qid", "query", "answers", "gold", "gold_annotated", "gold_t06",
                                          "exploration", ...}

`gold` holds the annotated chunks that contain the reference answer (review board pre-run step 8);
`gold_annotated` keeps the dataset's own labels (RepLiQA: long-answer coverage, MIRAGE: `support`),
`gold_t06` the containment gold at theta 0.6.

The sample is the 700 queries of spec §1 (stored in first_sample/) plus 700 drawn on their own;
the first 150 of the 700 by qid are the exploration set (spec amendments §7.1).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

from . import config
from .io import read_jsonl, sha, write_jsonl

UNANSWERABLE = "The answer is not found in the document."
UNANSWERABLE_PREFIX = "The document does not"  # e.g. "The document does not provide the specific name ..."
FIRST_SAMPLE_DIR = Path(__file__).parent / "first_sample"
# the board's 31-word stoplist and thresholds, fixed before looking at correctness
STOPWORDS = frozenset("the a an of to and in on for is was were be by with at as that this it its from or are "
                      "has have had which who what when".split())
CONTAINMENT = 0.5
CONTAINMENT_SENSITIVITY = 0.6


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


def gold_by_coverage(long_answer: str, candidates: list[dict], threshold: float = 0.5) -> tuple[list[dict], float]:
    """Candidates covering >= threshold of the long-answer tokens; if none does, the single
    best-covering candidate (spec §1), the earliest window on a tie."""
    la = _tokens(long_answer)
    if not la or not candidates:
        return [], 0.0
    scored = [(len(la & _tokens(c["text"])) / len(la), c) for c in candidates]
    best = max(s for s, _ in scored)
    gold = [c for s, c in scored if s >= threshold]
    if not gold:
        gold = [next(c for s, c in scored if s == best)]
    return gold, best


def answer_recall(answers: list[str], text: str) -> float:
    """Share of a reference answer's content words that the text holds, best over the answers."""
    words = _tokens(text)
    return max(len(a & words) / len(a) if a else 1.0 for a in (_tokens(s) - STOPWORDS for s in answers))


def gold_by_containment(answers: list[str], annotated: list[dict], theta: float) -> list[str]:
    """The annotated chunks that contain the answer (answer recall >= theta); if none does, the
    single best one, the earliest on a tie (review board pre-run step 8)."""
    scored = [(answer_recall(answers, c["text"]), c["id"]) for c in annotated]
    best = max(s for s, _ in scored)
    return [cid for s, cid in scored if s >= theta] or [next(cid for s, cid in scored if s == best)]


def gold_labels(answers: list[str], annotated: list[dict]) -> dict:
    return {"gold": gold_by_containment(answers, annotated, CONTAINMENT),
            "gold_annotated": [c["id"] for c in annotated],
            "gold_t06": gold_by_containment(answers, annotated, CONTAINMENT_SENSITIVITY)}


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
        covering, cover = gold_by_coverage(la, by_doc[r["document_id"]])
        if not covering:
            continue
        queries.append({"qid": r["question_id"], "query": r["question"], "answers": [ans],
                        "long_answer": la, **gold_labels([ans], covering), "gold_coverage": round(cover, 3),
                        "document_id": r["document_id"], "topic": r.get("document_topic")})
    return Dataset("repliqa", chunks, queries)


def build_mirage(rows) -> Dataset:
    chunks: list[dict] = []
    by_text: dict[str, str] = {}
    queries: list[dict] = []
    for r in rows:
        pool = r["doc_pool"]
        supported = {}
        for text, sup in zip(pool["doc_chunk"], pool["support"]):
            key = sha(text, 24)
            if key not in by_text:
                by_text[key] = f"m{len(by_text)}"
                chunks.append({"id": by_text[key], "text": text})
            if sup:
                supported.setdefault(by_text[key], {"id": by_text[key], "text": text})
        answers = [a for a in (r["answer"] if isinstance(r["answer"], list) else [r["answer"]]) if a and a.strip()]
        if not supported or not answers:
            continue
        queries.append({"qid": str(r["query_id"]), "query": r["query"], "answers": answers,
                        **gold_labels(answers, list(supported.values())), "source": r.get("source")})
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


def first_sample(name: str) -> list[str]:
    """qids of the 700-query sample of spec §1, the trial run's sample."""
    lines = (FIRST_SAMPLE_DIR / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line and not line.startswith("#")]


def extend_sample(queries: list[dict], first: list[str], n: int = config.N_QUERIES,
                  n_exploration: int = config.N_EXPLORATION, seed: int = config.SECOND_DRAW_SEED) -> list[dict]:
    """The first sample, minus queries no longer answerable, plus a draw from the other queries up to n.
    The first `n_exploration` of the first sample by qid get `exploration: true`; the draw never takes a
    query that shares a document with them."""
    by_qid = {q["qid"]: q for q in queries}
    kept = sorted((by_qid[qid] for qid in first if qid in by_qid), key=lambda q: q["qid"])
    taken = {q["qid"] for q in kept}
    exploration = {q["qid"] for q in kept[:n_exploration]}
    explored_docs = {q["document_id"] for q in kept[:n_exploration] if "document_id" in q}  # RepLiQA only
    rest = [q for q in queries if q["qid"] not in taken and q.get("document_id") not in explored_docs]
    sample = kept + sample_queries(rest, n - len(kept), seed)
    return sorted(({**q, "exploration": q["qid"] in exploration} for q in sample), key=lambda q: q["qid"])


def save(ds: Dataset, first: list[str], n: int = config.N_QUERIES) -> dict:
    d = config.dataset_dir(ds.name)
    sample = extend_sample(ds.queries, first, n)
    write_jsonl(d / "corpus.jsonl", ds.chunks)
    write_jsonl(d / "queries.jsonl", sample)
    mean = lambda field: round(sum(len(q[field]) for q in sample) / max(1, len(sample)), 3)  # noqa: E731
    answerable = {q["qid"] for q in ds.queries}
    info = {"dataset": ds.name, "chunks": len(ds.chunks), "answerable_queries": len(ds.queries),
            "sampled_queries": len(sample), "exploration_queries": sum(q["exploration"] for q in sample),
            "first_sample_not_answerable": [qid for qid in first if qid not in answerable],
            "mean_gold_per_query": mean("gold"), "multi_gold_queries": sum(len(q["gold"]) > 1 for q in sample),
            "mean_gold_annotated": mean("gold_annotated"), "mean_gold_t06": mean("gold_t06"),
            "corpus_hash": ds.corpus_hash()}
    return info


def load(name: str, query_set: str | None = None) -> Dataset:
    """query_set "exploration" or "confirmation" keeps only that set (spec amendments §7.1); None keeps all."""
    d = config.dataset_dir(name)
    chunks = list(read_jsonl(d / "corpus.jsonl"))
    queries = list(read_jsonl(d / "queries.jsonl"))
    if not chunks or not queries:
        raise FileNotFoundError(f"run `python -m arena corpus --dataset {name}` first")
    if query_set is not None:
        flag = {"exploration": True, "confirmation": False}[query_set]
        queries = [q for q in queries if q["exploration"] is flag]
    return Dataset(name, chunks, queries)
