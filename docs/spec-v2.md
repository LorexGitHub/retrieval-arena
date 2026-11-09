# retrieval-arena v2: specification

Status: **approved 2026-10-03** (fast-track: all ten open design tickets on the map
[Map: retrieval-arena v2 thesis harness](https://github.com/LorexGitHub/retrieval-arena/issues/1)
answered in one pass). Terms follow [CONTEXT.md](../CONTEXT.md). Methods and their source papers
are in [evaluation-design.md](evaluation-design.md) and [`research/`](research/).

Each section below resolves one map ticket. Paste the section into its ticket as the
resolution comment and close the ticket.

## 1. Which dataset and corpus does the experiment use? (#11)

- **Primary dataset: RepLiQA, split `repliqa_4`** (Monteiro et al., NeurIPS 2024 D&B). Fictional,
  human-written documents: no contamination of embedding models, large headroom (pilot 0.48).
  **Amendment to the exposé:** fictional content instead of real-world facts.
- **Replication dataset: MIRAGE** (Park et al., Findings of NAACL 2025).
- **RepLiQA corpus:** every distinct `document_extracted` of the split, cut into fixed
  250-word windows without overlap (≈15.7k chunks). Chunk id = `<document_id>#<window>`.
  **Annotated chunks:** windows of the query's own document covering ≥ 50 % of the `long_answer`
  tokens, or the single best-covering window if none reaches 50 % (1.21 per query on the first 700).
  Reference answer = `answer`.
- **MIRAGE corpus:** the dataset's own chunks, deduplicated by text (≈36.9k). Annotated
  chunks = pool chunks with `support = 1`. Reference answers = the `answer` list.
- **Gold chunks, both datasets:** the annotated chunks whose content-word recall of a reference
  answer is ≥ 0.5 (31-word stoplist), or the single best one if none reaches it (review board
  pre-run step 8). RepLiQA: 1.05 per query on the first 700. The corpus stage stores the annotated
  chunks as `gold_annotated` and the gold at θ = 0.6 as `gold_t06`.
- Unanswerable queries are dropped (RepLiQA: `long_answer` empty/`NA`, answer "The answer is
  not found in the document.", or an answer starting "The document does not").
- Both datasets and every embedding model load at a fixed Hugging Face commit (`config.py`),
  nomic's remote code included; the manifest records each one.
- **Queries per dataset: 700**, a seeded random sample (seed 0). Pilot σ_d ≈ 0.40–0.47 puts the
  floor at ~500–700 (Sakai, IRJ 2016; computed in comparing-embedding-models.md §4).
- MIRAGE's PopQA slice is reported separately (contamination; qa-datasets.md).

## 2. Which embedding models form the roster? (#12)

Ten embedding models, weak to strong, run through **sentence-transformers** (the reference
implementation, so no fidelity gate is needed), each with its own query/document prompts,
L2-normalised, cosine similarity, each at its own maximum length, capped at 512:

| key | Hugging Face id | query prompt | document prompt |
|---|---|---|---|
| minilm-l6 | sentence-transformers/all-MiniLM-L6-v2 | – | – |
| minilm-l12 | sentence-transformers/all-MiniLM-L12-v2 | – | – |
| mpnet | sentence-transformers/all-mpnet-base-v2 | – | – |
| e5-small | intfloat/e5-small-v2 | `query: ` | `passage: ` |
| gte-small | thenlper/gte-small | – | – |
| bge-small | BAAI/bge-small-en-v1.5 | `Represent this sentence for searching relevant passages: ` | – |
| bge-base | BAAI/bge-base-en-v1.5 | same as bge-small | – |
| nomic | nomic-ai/nomic-embed-text-v1.5 | `search_query: ` | `search_document: ` |
| bge-large | BAAI/bge-large-en-v1.5 | same as bge-small | – |
| qwen3-0.6b | Qwen/Qwen3-Embedding-0.6B | `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:` | – |

- The corpus is embedded **once per embedding model** and cached under a key of model spec +
  corpus hash. Search is **exact** (brute-force dot product), as MTEB does; ties are broken by
  score, then chunk id (Lin & Yang, SIGIR 2019).
- **Fallback:** if Qwen3-Embedding-0.6B is still unusably slow in the fresh environment
  (pilot: 194 s for 2 chunks under torch 2.4.1 + transformers 5.7), it is replaced by
  `thenlper/gte-base`. Record which one ran.
- Parameters, dimension, max tokens and measured chunks/s are logged for the cost tie-breaker.

## 3. Where does Pinecone earn its place? (#13)

**Not at all.** Pinecone search is approximate only, with no exact switch (#5), and the
standing cut order drops Pinecone first. Out of scope for v2.

## 4. Which generator and judge, served how? (#14)

- **Generator: Qwen3.5-9B** (`qwen3.5:9b`, Q4_K_M), the pilot's stand-in: GPU-resident,
  repeatable (79/80 identical reruns), never abstains.
- **Judge: Gemma 4 12B** (`gemma4:12b`), a different family than the generator, against
  self-preference (Zheng et al., NeurIPS 2023 D&B; Panickssery et al. 2024).
- **Serving:** Ollama (Vulkan backend) on this machine, native `/api/chat`; `temperature 0`,
  `seed 42`, thinking off, `num_ctx 8192`, one request at a time, retries with back-off
  (the pilot saw 4 server crashes in ~770 calls). Embedding and generation never run at the
  same time.
- **Hosted fallback** only if the judge fails validation (§7).
- Constraints kept: the generator is not Llama-3.1-8B (MIRAGE filtered queries with it).
  RepLiQA `repliqa_4` (2025-06-09) predates Qwen3.5 (Feb 2026); the pilot's No-Context token
  recall of 0.15 shows no sign of leakage — report this check.

## 5. What k, metric cutoffs, prompt and answer format does every trial use? (#17)

- **k = 5** for every retriever condition; Oracle gets up to 5 gold chunks.
- Retrieval metrics at **@5** (the generator's k; Rau et al., BERGEN, Findings of EMNLP 2024),
  plus **@10** for comparison with MTEB.
- Chunks in rank order, formatted `[1] text … [5] text`; the pilot prompt, short answer
  (a few words, at most one sentence), `num_predict 96`.

## 6. How is answer quality scored? (#15)

- **Primary outcome: binary reference-guided judge correctness**, one judge call per trial
  (Adlakha et al., TACL 2024; Thakur et al., arXiv 2406.12624). Abstention = incorrect;
  the abstention rate per condition is reported separately.
- **Every trial, no judge cost:** token recall, containment, exact match, ROUGE-L F1, and
  semantic similarity with `sentence-transformers/all-distilroberta-v1` (outside the roster,
  so the outcome is not measured with a predictor).
- **Secondary, judge-scored on a deterministic 1-in-5 subsample of trials with context:**
  faithfulness (yes / partial / no → 1 / 0.5 / 0) and answer relevancy (yes / no), in one call.
  Faithfulness is **undefined** under No-Context and stored as missing, never as 0.
  **Amendment:** not every metric for every trial.

## 7. How is the judge validated? (#16)

- One annotator (David), **blind** to condition and judge verdict, binary labels.
- **Development set: 30 trials** for any judge-prompt tuning; **validation set: 120 untouched
  trials**, both stratified across all 13 conditions.
- **Krippendorff's α ≥ 0.667 floor, 0.80 target** (Krippendorff 2004), with a query-bootstrap CI;
  percent agreement reported alongside, never alone (Thakur et al.). **Amendment (2026-10-31):**
  α replaces Cohen's κ, because Krippendorff states both thresholds for α only (analysis plan,
  last section).
- **Test–retest:** the judge re-scores the validation set; identical-verdict rate reported.
- If α < 0.667: one more prompt revision on the development set; if it still fails, switch the
  judge to the hosted fallback and re-validate.

## 8. Which relevance labels do the retrieval metrics use? (#20)

**Answer containment** is primary: the gold chunks of §1. The annotated chunks
(`gold_annotated`) and the gold at θ = 0.6 (`gold_t06`) are sensitivity analyses. The review
board's blind check found containment right more often than coverage (10 of 15); eRAG's
containment labels likewise beat provenance labels (Salemi & Zamani, SIGIR 2024).

## 9. What is the analysis plan? (#18)

[evaluation-design.md](evaluation-design.md) §5 is the pre-registered plan, frozen before the
main run. Fixed values: **SESOI 0.05**; **Holm** over the 45 embedding-model pairs per outcome
and dataset; correlations over the **11 retriever conditions** (BM25 included); Oracle and
No-Context enter **only** the headroom analysis; the query is the resampling unit. Implemented
in `arena/stats.py` and `notebooks/analysis_v2.ipynb`.

## 10. What is the harness architecture? (#19)

- **Python end-to-end**, new package `arena/` beside the old app (old app untouched until v2 runs;
  removing it is a later effort).
- **Stages**, each resumable (re-running skips finished work):
  `corpus → retrieve → generate → judge → similarity → score`, plus `annotate` and `agreement`.
- **BM25:** `bm25s` in Lucene mode, `k1 = 0.9`, `b = 0.4`, English stopwords + Snowball stemmer.
  **Deviation from #6** (Anserini): same scoring function and parameters, no Java dependency.
- **Output:** `data/v2/<dataset>/trials.parquet`, one row per trial (query × condition), with
  every metric, the rank of the first gold chunk, the gold count, the full top-10 ids and scores.
- **Manifest** per dataset: package versions, embedding model ids, Ollama model digests,
  prompts, seeds, k, BM25 parameters.
- Tests run on a fake encoder and a fake LLM.

## Run budget

13 conditions (10 embedding models, BM25, Oracle, No-Context) × 700 queries ≈ 9.1k trials per
dataset: ≈ 9 h generation + ≈ 14 h judging per dataset, about **2 days for both** on this machine
(pilot throughput). Corpus embedding: minutes for the small models, a few hours for bge-large and
Qwen3 on CPU.
