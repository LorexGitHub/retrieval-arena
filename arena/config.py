"""Fixed experiment configuration (docs/spec-v2.md). Change only by amending the spec."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("ARENA_DATA_DIR", ROOT / "data" / "v2"))
CACHE_DIR = Path(os.getenv("ARENA_CACHE_DIR", DATA_DIR / "cache"))

K = 5                    # chunks the generator sees (spec §5)
CUTOFFS = (5, 10)        # retrieval-metric cutoffs (spec §5)
TOP_N = 100              # ranks stored per retriever condition (for first-gold rank)
N_QUERIES = 700          # per dataset (spec §1)
SAMPLE_SEED = 0
ANNOTATION_SEED = 7      # judge-validation sample (spec §7)
ANALYSIS_SEED = 0        # bootstrap / permutation seed in arena/stats.py
CHUNK_WORDS = 250        # RepLiQA windows (spec §1)

BM25 = {"method": "lucene", "k1": 0.9, "b": 0.4, "stopwords": "en", "stemmer": "english"}

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
GENERATOR_MODEL = os.getenv("ARENA_GENERATOR", "qwen3.5:9b")
JUDGE_MODEL = os.getenv("ARENA_JUDGE", "gemma4:12b")
GEN_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 96}
JUDGE_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 64}
SECONDARY_EVERY = 5      # faithfulness/relevancy on 1-in-5 trials with context (spec §6)

SIMILARITY_MODEL = "sentence-transformers/all-distilroberta-v1"  # outside the roster (spec §6)
MAX_SEQ_LENGTH = 512     # cap on each model's native max length (board step 2)

BGE_Q = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class EmbeddingSpec:
    key: str
    hf_id: str
    query_prompt: str = ""
    doc_prompt: str = ""
    trust_remote_code: bool = False
    max_len: int | None = None  # forced max length; None = the model's native one, capped at MAX_SEQ_LENGTH
    extra: dict = field(default_factory=dict)

    def fingerprint(self, max_seq_length: int | None) -> str:
        """The cache key passes the length the loaded model really uses; None reads `native`."""
        return f"{self.hf_id}|q={self.query_prompt!r}|d={self.doc_prompt!r}|len={max_seq_length or 'native'}|norm"


ROSTER: list[EmbeddingSpec] = [
    EmbeddingSpec("minilm-l6", "sentence-transformers/all-MiniLM-L6-v2"),
    EmbeddingSpec("minilm-l12", "sentence-transformers/all-MiniLM-L12-v2"),
    EmbeddingSpec("mpnet", "sentence-transformers/all-mpnet-base-v2"),
    EmbeddingSpec("e5-small", "intfloat/e5-small-v2", "query: ", "passage: "),
    EmbeddingSpec("gte-small", "thenlper/gte-small"),
    EmbeddingSpec("bge-small", "BAAI/bge-small-en-v1.5", BGE_Q),
    EmbeddingSpec("bge-base", "BAAI/bge-base-en-v1.5", BGE_Q),
    EmbeddingSpec("nomic", "nomic-ai/nomic-embed-text-v1.5", "search_query: ", "search_document: ",
                  trust_remote_code=True),
    EmbeddingSpec("bge-large", "BAAI/bge-large-en-v1.5", BGE_Q),
    EmbeddingSpec("qwen3-0.6b", "Qwen/Qwen3-Embedding-0.6B",
                  "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"),
]
FALLBACKS = {"qwen3-0.6b": EmbeddingSpec("gte-base", "thenlper/gte-base")}
# Sensitivity conditions, keyed by the roster model they re-run with one setting changed (board
# step 3). They are retrieved, generated and judged like the roster, but no confirmatory analysis
# sees them; stats.sensitivity reports each on one line.
SENSITIVITY = {"minilm-l12": EmbeddingSpec("minilm-l12-512", "sentence-transformers/all-MiniLM-L12-v2", max_len=512)}

ANCHORS = ("oracle", "no_context")
BM25_KEY = "bm25"


def roster(keys: list[str] | None = None) -> list[EmbeddingSpec]:
    """Roster, then the sensitivity conditions, in spec order; `keys` may name fallbacks (e.g. gte-base)."""
    default = ROSTER + list(SENSITIVITY.values())
    allspecs = {s.key: s for s in default + list(FALLBACKS.values())}
    if not keys:
        return default
    unknown = [k for k in keys if k not in allspecs]
    if unknown:
        raise KeyError(f"unknown embedding model(s): {unknown}; known: {sorted(allspecs)}")
    return [allspecs[k] for k in keys]


def condition_kind(condition: str) -> str:
    if condition in ANCHORS:
        return "anchor"
    if condition == BM25_KEY:
        return "bm25"
    if condition in {s.key for s in SENSITIVITY.values()}:
        return "sensitivity"
    return "embedding"


def dataset_dir(dataset: str) -> Path:
    d = DATA_DIR / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d
