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
N_QUERIES = 1400         # per dataset (spec amendments §7.1)
N_EXPLORATION = 150      # queries of the trial run, flagged `exploration` (spec amendments §7.1)
SAMPLE_SEED = 0
SECOND_DRAW_SEED = SAMPLE_SEED + 1  # the 700 queries added to the first 700 (spec amendments §7.1)
ANNOTATION_SEED = 7      # judge-validation sample (spec §7)
ANALYSIS_SEED = 0        # bootstrap / permutation seed in arena/stats.py
CHUNK_WORDS = 250        # RepLiQA windows (spec §1)


@dataclass(frozen=True)
class HFDataset:
    hf_id: str
    split: str
    revision: str  # Hugging Face commit SHA


DATASETS = {
    "repliqa": HFDataset("ServiceNow/repliqa", "repliqa_4", "bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd"),
    "mirage": HFDataset("nlpai-lab/mirage", "train", "555802bf1c7da0e17a04d2654cfde6608f4d4c90"),
}

BM25 = {"method": "lucene", "k1": 0.9, "b": 0.4, "stopwords": "en", "stemmer": "english"}

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
GENERATORS = ("nemotron-3-nano:4b", "qwen3.5:9b", "granite4.1:30b")  # equal, by size (spec amendments §2)
JUDGES = ("gemma4:12b", "llama3.3:70b", "mistral-small3.2:24b")  # first: the tie-break judge (§1.2)
LEGACY_GENERATOR = "qwen3.5:9b"  # wrote every row that predates the generator in the record key (§0)
GEN_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 96}
JUDGE_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 64}
SECONDARY_EVERY = 5      # faithfulness/relevancy on 1-in-5 trials with context (spec §6)

SIMILARITY_MODEL = "sentence-transformers/all-distilroberta-v1"  # outside the roster (spec §6)
SIMILARITY_REVISION = "842eaed40bee4d61673a81c92d5689a8fed7a09f"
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
    revision: str = field(kw_only=True)  # Hugging Face commit SHA of hf_id
    code_revision: str | None = field(default=None, kw_only=True)  # commit SHA of the repo holding remote code

    def fingerprint(self, max_seq_length: int | None) -> str:
        """The cache key passes the length the loaded model really uses; None reads `native`."""
        code = f"|code@{self.code_revision}" if self.code_revision else ""
        return (f"{self.hf_id}@{self.revision}{code}|q={self.query_prompt!r}|d={self.doc_prompt!r}"
                f"|len={max_seq_length or 'native'}|norm")


ROSTER: list[EmbeddingSpec] = [
    EmbeddingSpec("minilm-l6", "sentence-transformers/all-MiniLM-L6-v2",
                  revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    EmbeddingSpec("minilm-l12", "sentence-transformers/all-MiniLM-L12-v2",
                  revision="a50ef00143b4d5391434df20ae11632588ac25be"),
    EmbeddingSpec("mpnet", "sentence-transformers/all-mpnet-base-v2",
                  revision="e8c3b32edf5434bc2275fc9bab85f82640a19130"),
    EmbeddingSpec("e5-small", "intfloat/e5-small-v2", "query: ", "passage: ",
                  revision="ffb93f3bd4047442299a41ebb6fa998a38507c52"),
    EmbeddingSpec("gte-small", "thenlper/gte-small", revision="17e1f347d17fe144873b1201da91788898c639cd"),
    EmbeddingSpec("bge-small", "BAAI/bge-small-en-v1.5", BGE_Q, revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    EmbeddingSpec("bge-base", "BAAI/bge-base-en-v1.5", BGE_Q, revision="a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"),
    EmbeddingSpec("nomic", "nomic-ai/nomic-embed-text-v1.5", "search_query: ", "search_document: ",
                  trust_remote_code=True, revision="e9b6763023c676ca8431644204f50c2b100d9aab",
                  code_revision="7710840340a098cfb869c4f65e87cf2b1b70caca"),  # nomic-ai/nomic-bert-2048
    EmbeddingSpec("bge-large", "BAAI/bge-large-en-v1.5", BGE_Q, revision="d4aa6901d3a41ba39fb536a557fa166f842b0e09"),
    EmbeddingSpec("qwen3-0.6b", "Qwen/Qwen3-Embedding-0.6B",
                  "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
                  revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
]
FALLBACKS = {"qwen3-0.6b": EmbeddingSpec("gte-base", "thenlper/gte-base",
                                         revision="c078288308d8dee004ab72c6191778064285ec0c")}
# Sensitivity conditions, keyed by the roster model they re-run with one setting changed (board
# step 3). They are retrieved, generated and judged like the roster, but no confirmatory analysis
# sees them; stats.sensitivity reports each on one line.
SENSITIVITY = {"minilm-l12": EmbeddingSpec("minilm-l12-512", "sentence-transformers/all-MiniLM-L12-v2", max_len=512,
                                           revision="a50ef00143b4d5391434df20ae11632588ac25be")}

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


def labels_dir() -> Path:
    """The label sample spans both datasets (spec amendments §3.2), so it lives beside them."""
    d = DATA_DIR / "labels"
    d.mkdir(parents=True, exist_ok=True)
    return d
