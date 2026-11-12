"""Fixed experiment configuration (docs/spec-v2.md). Change only by amending the spec."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("ARENA_DATA_DIR", ROOT / "data" / "v2"))
CACHE_DIR = Path(os.getenv("ARENA_CACHE_DIR", DATA_DIR / "cache"))

K = 5                    # chunks the generator sees (spec §5)
CUTOFFS = (1, 3, 5, 10)  # retrieval-metric cutoffs (spec §5; Hit@1 and Hit@3 since 2026-11-06)
TOP_N = 100              # ranks stored per retriever condition (for first-gold rank)
N_QUERIES = 1000         # per dataset (spec amendments §7.1; 1,400 until 2026-11-06)
N_EXPLORATION = 150      # queries of the trial run, flagged `exploration` (spec amendments §7.1)
SAMPLE_SEED = 0
SECOND_DRAW_SEED = SAMPLE_SEED + 1  # the 700 queries added to the first 700 (spec amendments §7.1)
ANNOTATION_SEED = 7      # judge-validation sample (spec §7)
ANALYSIS_SEED = 0        # bootstrap / permutation seed in arena/stats.py
CKA_CHUNKS = 5000        # corpus rows linear CKA compares, drawn with ANALYSIS_SEED (spec amendments §6.1)
DUPLICATE_PROBES = 200   # RepLiQA windows the load check embeds to find one model under two names
DUPLICATE_CKA = 0.999    # linear CKA from which two models count as one (closest distinct pair: 0.94)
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
# asked in this order; first: the tie-break judge (§1.2); last: asked on confirmation queries only where
# the others leave the panel verdict open (§1.1, 2026-11-06)
JUDGES = ("gemma4:12b", "mistral-small3.2:24b", "llama3.3:70b")
LEGACY_GENERATOR = "qwen3.5:9b"  # wrote every row that predates the generator in the record key (§0)
GEN_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 96}
JUDGE_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 64}
SECONDARY_EVERY = 5      # faithfulness/relevancy on 1-in-5 trials with context (spec §6)

SIMILARITY_MODEL = "sentence-transformers/all-distilroberta-v1"  # outside the roster (spec §6)
SIMILARITY_REVISION = "842eaed40bee4d61673a81c92d5689a8fed7a09f"
MAX_SEQ_LENGTH = 512     # cap on each model's native max length (board step 2)

BGE_Q = "Represent this sentence for searching relevant passages: "
QWEN3_Q = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"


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
    family: str = field(kw_only=True)  # the series a size ladder groups by (spec amendments §5)
    n_parameters: int = field(kw_only=True)  # MTEB's count at tag 2.24.14, embedding layer included (§5)
    block: int = field(default=0, kw_only=True)  # 0: the roster of spec §2; 1 and 2: spec amendments §4.2
    dtype: str | None = field(default=None, kw_only=True)  # torch dtype to load in; None = the default float32

    def fingerprint(self, max_seq_length: int | None) -> str:
        """The cache key passes the length the loaded model really uses; None reads `native`."""
        code = f"|code@{self.code_revision}" if self.code_revision else ""
        dtype = f"|dtype={self.dtype}" if self.dtype else ""
        return (f"{self.hf_id}@{self.revision}{code}|q={self.query_prompt!r}|d={self.doc_prompt!r}"
                f"|len={max_seq_length or 'native'}{dtype}|norm")


ROSTER: list[EmbeddingSpec] = [
    EmbeddingSpec("minilm-l6", "sentence-transformers/all-MiniLM-L6-v2",
                  revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41", family="all-MiniLM", n_parameters=22_713_216),
    EmbeddingSpec("minilm-l12", "sentence-transformers/all-MiniLM-L12-v2",
                  revision="a50ef00143b4d5391434df20ae11632588ac25be", family="all-MiniLM", n_parameters=33_360_000),
    EmbeddingSpec("mpnet", "sentence-transformers/all-mpnet-base-v2",
                  revision="e8c3b32edf5434bc2275fc9bab85f82640a19130", family="all-mpnet", n_parameters=109_486_464),
    EmbeddingSpec("e5-small", "intfloat/e5-small-v2", "query: ", "passage: ",
                  revision="ffb93f3bd4047442299a41ebb6fa998a38507c52", family="e5-v2", n_parameters=33_000_000),
    EmbeddingSpec("gte-small", "thenlper/gte-small",
                  revision="17e1f347d17fe144873b1201da91788898c639cd", family="gte", n_parameters=33_360_512),
    EmbeddingSpec("bge-small", "BAAI/bge-small-en-v1.5", BGE_Q,
                  revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", family="bge-en-v1.5", n_parameters=33_400_000),
    EmbeddingSpec("bge-base", "BAAI/bge-base-en-v1.5", BGE_Q,
                  revision="a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", family="bge-en-v1.5", n_parameters=109_000_000),
    EmbeddingSpec("nomic", "nomic-ai/nomic-embed-text-v1.5", "search_query: ", "search_document: ",
                  trust_remote_code=True, revision="e9b6763023c676ca8431644204f50c2b100d9aab",
                  code_revision="7710840340a098cfb869c4f65e87cf2b1b70caca",  # nomic-ai/nomic-bert-2048
                  family="nomic-embed-text", n_parameters=136_731_648),
    EmbeddingSpec("bge-large", "BAAI/bge-large-en-v1.5", BGE_Q,
                  revision="d4aa6901d3a41ba39fb536a557fa166f842b0e09", family="bge-en-v1.5", n_parameters=335_000_000),
    EmbeddingSpec("qwen3-0.6b", "Qwen/Qwen3-Embedding-0.6B", QWEN3_Q,
                  revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", family="Qwen3-Embedding",
                  n_parameters=595_776_512),
]
FALLBACKS = {"qwen3-0.6b": EmbeddingSpec("gte-base", "thenlper/gte-base",
                                         revision="c078288308d8dee004ab72c6191778064285ec0c", family="gte",
                                         n_parameters=109_482_752)}
# Sensitivity conditions, keyed by the roster model they re-run with one setting changed (board
# step 3). They are retrieved, generated and judged like the roster, but no confirmatory analysis
# sees them; stats.sensitivity reports each on one line.
SENSITIVITY = {"minilm-l12": EmbeddingSpec("minilm-l12-512", "sentence-transformers/all-MiniLM-L12-v2", max_len=512,
                                           revision="a50ef00143b4d5391434df20ae11632588ac25be", family="all-MiniLM",
                                           n_parameters=33_360_000)}
# Block 1 (spec amendments §4.2): the two larger steps of the Qwen3-Embedding ladder (§5), then one
# model per cell as docs/research/roster-block/draw.py drew them. Every pre-registered analysis stays
# on block 0 (§4.4). Models above 1B parameters load in bfloat16. Prompts are the ones MTEB's loader or
# the model's own sentence-transformers config uses at the pinned commit; revisions are main on 2026-10-18.
BLOCK_1_FIXED = [
    EmbeddingSpec("qwen3-4b", "Qwen/Qwen3-Embedding-4B", QWEN3_Q, revision="5cf2132abc99cad020ac570b19d031efec650f2b",
                  family="Qwen3-Embedding", n_parameters=4_021_774_336, block=1, dtype="bfloat16"),
    EmbeddingSpec("qwen3-8b", "Qwen/Qwen3-Embedding-8B", QWEN3_Q, revision="1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
                  family="Qwen3-Embedding", n_parameters=7_567_295_488, block=1, dtype="bfloat16"),
]
BLOCK_1_DRAWN = [  # in draw order; keys and sizes as in docs/research/roster-block/roster-block.tsv
    EmbeddingSpec("sentence_croissant_alpha_v0.4", "manu/sentence_croissant_alpha_v0.4",
                  revision="0ce6372e6a3c21134dcf26dcde13cca869c767fc", family="sentence_croissant",
                  n_parameters=1_279_887_360, block=1, dtype="bfloat16"),
    EmbeddingSpec("multilingual-e5-small", "intfloat/multilingual-e5-small", "query: ", "passage: ",
                  revision="614241f622f53c4eeff9890bdc4f31cfecc418b3", family="multilingual-e5",
                  n_parameters=118_000_000, block=1),
    EmbeddingSpec("labse", "sentence-transformers/LaBSE",
                  revision="836121a0533e5664b21c7aacc5d22951f2b8b25b", family="LaBSE",
                  n_parameters=470_926_848, block=1),
    EmbeddingSpec("static-retrieval-mrl-en-v1", "sentence-transformers/static-retrieval-mrl-en-v1",
                  revision="f60985c706f192d45d218078e49e5a8b6f15283a", family="static-retrieval-mrl",
                  n_parameters=31_254_528, block=1),
    EmbeddingSpec("granite-embedding-125m-english", "ibm-granite/granite-embedding-125m-english",
                  revision="4ab61ffd423be45cd932b21a7c696063d82bf45f", family="granite-embedding",
                  n_parameters=124_645_632, block=1),
    EmbeddingSpec("gemma-2b-embeddings", "Jaume/gemma-2b-embeddings",
                  revision="86431f65d7c3f66b2af096c61e614a2958f191f1", family="gemma-2b-embeddings",
                  n_parameters=2_506_172_416, block=1, dtype="bfloat16"),
    EmbeddingSpec("granite-embedding-small-english-r2", "ibm-granite/granite-embedding-small-english-r2",
                  revision="2ab6fa8ea2d674564defd37171ae19079b864b33", family="granite-embedding-r2",
                  n_parameters=47_662_464, block=1),
    EmbeddingSpec("inf-retriever-v1-1.5b", "infly/inf-retriever-v1-1.5b", QWEN3_Q + " ",  # its ST config adds the space
                  revision="476f2840b314cce3ef5a1de240012069c55687fa", family="inf-retriever-v1",
                  n_parameters=1_543_268_864, block=1, dtype="bfloat16"),
    EmbeddingSpec("mdbr-leaf-mt", "MongoDB/mdbr-leaf-mt", BGE_Q,  # drawn for block 2 (main on 2026-10-30), moved up when slx-v0.1 was skipped
                  revision="1ed41b22ce166d66c24f88ebfc340e1f03adb20f", family="mdbr-leaf",
                  n_parameters=22_713_216, block=1),
]
BLOCK_1 = BLOCK_1_FIXED + BLOCK_1_DRAWN
# Block 2 (spec amendments §4.2), drawn 2026-10-30 before any confirmation verdict: the same walk of
# draw.py once more, one model per cell; the cell T3 < 100M has no model left, so the block has 8. Since
# 2026-11-06 it always runs and enters every analysis (§4.4). Revisions are main on 2026-10-30.
BLOCK_2 = [  # in draw order; keys and sizes as in docs/research/roster-block/roster-block.tsv
    EmbeddingSpec("tarka-embedding-150m-v1", "Tarka-AIR/Tarka-Embedding-150M-V1", "task: search result | query: ",
                  "title: none | text: ", revision="5df238e46d9bf6d944063415a7967810a8f92cc8",
                  family="Tarka-Embedding", n_parameters=155_714_304, block=2),
    EmbeddingSpec("arabic-minilm-l12-v2-all-nli-triplet",
                  "Omartificial-Intelligence-Space/Arabic-MiniLM-L12-v2-all-nli-triplet",
                  revision="e956be2abf7ba32c706ab74d108efc87d59915d8", family="Arabic-MiniLM",
                  n_parameters=117_653_760, block=2),
    EmbeddingSpec("nomic-embed-text-v2-moe", "nomic-ai/nomic-embed-text-v2-moe", "search_query: ", "search_document: ",
                  trust_remote_code=True, revision="1066b6599d099fbb93dfcb64f9c37a7c9e503e85",
                  code_revision="7710840340a098cfb869c4f65e87cf2b1b70caca",  # nomic-ai/nomic-bert-2048
                  family="nomic-embed-text-v2", n_parameters=475_292_928, block=2),
    EmbeddingSpec("sentence_croissant_alpha_v0.2", "manu/sentence_croissant_alpha_v0.2",
                  revision="4610b8cea65d7dd59e0b04af50753933fe5b29b2", family="sentence_croissant",
                  n_parameters=1_279_887_360, block=2, dtype="bfloat16"),
    EmbeddingSpec("rubert-tiny-turbo", "sergeyzh/rubert-tiny-turbo",
                  revision="93769a3baad2b037e5c2e4312fccf6bcfe082bf1", family="rubert-tiny",
                  n_parameters=29_200_000, block=2),
    EmbeddingSpec("jina-embedding-s-en-v1", "jinaai/jina-embedding-s-en-v1",  # main on 2026-11-10
                  revision="5ac6cd473e2324c6d5f9e558a6a9f65abb57143e", family="jina-embedding-v1",
                  n_parameters=35_330_816, block=2),
    EmbeddingSpec("f2llm-v2-8b", "codefuse-ai/F2LLM-v2-8B",
                  "Instruct: Given a question, retrieve passages that can help answer the question.\nQuery: ",
                  revision="2f1beedbb8dca5318a76dce6e33576aff8cc6e98", family="F2LLM-v2",
                  n_parameters=7_568_405_504, block=2, dtype="bfloat16"),
    EmbeddingSpec("sgpt-bloom-7b1-msmarco", "bigscience/sgpt-bloom-7b1-msmarco",
                  revision="dc579f3d2d5a0795eba2049e16c3e36c74007ad3", family="sgpt-bloom",
                  n_parameters=7_068_205_056, block=2, dtype="bfloat16"),
]
# The families whose sizes are compared step by step (spec amendments §5); stats.size_ladders orders
# each by n_parameters. MiniLM-L6 reads 256 tokens and L12 128, so that step also changes input length.
LADDERS = ("bge-en-v1.5", "all-MiniLM", "Qwen3-Embedding")

ANCHORS = ("oracle", "no_context")
BM25_KEY = "bm25"


def roster(keys: list[str] | None = None) -> list[EmbeddingSpec]:
    """Block 0, the sensitivity conditions, then blocks 1 and 2; `keys` may name fallbacks (e.g. gte-base)."""
    default = ROSTER + list(SENSITIVITY.values()) + BLOCK_1 + BLOCK_2
    allspecs = {s.key: s for s in default + list(FALLBACKS.values())}
    if not keys:
        return default
    unknown = [k for k in keys if k not in allspecs]
    if unknown:
        raise KeyError(f"unknown embedding model(s): {unknown}; known: {sorted(allspecs)}")
    return [allspecs[k] for k in keys]


_BLOCKS = {s.key: s.block for s in roster() + list(FALLBACKS.values())}


def block_of(condition: str) -> int:
    """The block of an embedding model's condition; BM25 and the anchors belong to block 0."""
    return _BLOCKS.get(condition, 0)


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
