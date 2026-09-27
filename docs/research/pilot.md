# Pilot: do shortlisted datasets give retrieval spread and headroom?

Ticket: [Pilot: do shortlisted datasets give retrieval spread and headroom?](https://github.com/LorexGitHub/retrieval-arena/issues/10), on the map [Map: retrieval-arena v2 thesis harness](https://github.com/LorexGitHub/retrieval-arena/issues/1). Run 2026-09-27 on this machine (Ryzen 5 5600X, 32 GB RAM, Radeon RX 6700 XT). Throwaway probe: [`pilot/`](pilot/) holds the scripts, the full numbers ([`pilot/summary.md`](pilot/summary.md)), the embedding timings and the server-crash log.

## Answer

Yes on both counts, for both RepLiQA and MIRAGE. But **50 queries per dataset can't show retrieval quality in answer quality**, and a few assumptions from the research tickets didn't hold on this machine.

| | RepLiQA (`repliqa_4`) | MIRAGE |
|---|---|---|
| Corpus | 15,660 chunks (250-word windows over 3,590 documents) | 36,864 chunks (the dataset's own) |
| Hit@5, embedding models | MiniLM-L6 0.71 · bge-small 0.76 · bge-base 0.79 | MiniLM-L6 0.82 · bge-small 0.91 |
| Hit@5, BM25 | **0.94**, above every embedding model | 0.71, below them |
| Queries where all retrievers agree on Hit@5 | 60% | 67% |
| No-Context → Oracle, token recall | 0.15 → 0.63 (headroom 0.48) | 0.12 → 0.97 (headroom 0.85) |
| Headroom share, token recall | BM25 1.00 · MiniLM 0.76 · bge-small 0.89 · bge-base 0.73 | BM25 0.73 · MiniLM 0.78 · bge-small 0.79 |
| SD of paired answer-quality differences between embedding models | ≈ 0.40 | ≈ 0.47 |
| ICC(1) of answer quality by query | 0.26 | 0.02 |
| Identical output on rerun | 40/40 | 39/40 |

Retrieval: 1,000 sampled answerable queries per dataset, exact search, 95% query-bootstrap CIs in `pilot/summary.md`. Generation: the first 50 of those queries per dataset, stand-in generator `qwen3.5:9b` via Ollama, scored with token recall and containment against the reference answer (no judge). Retrieved conditions get the top 5 chunks.

## Findings

1. **Retrieval spreads.** Unlike the old runs (everything at Hit@5 = 1.0), no retriever is near a ceiling on either corpus. Within each query, NDCG@10 varies across retrievers with an SD of about 0.21, and a third to two fifths of queries separate the retrievers on Hit@5.
2. **BM25 dominates RepLiQA.** At 0.94 Hit@5, it beats every embedding model, as the dataset research warned: annotators wrote the questions while reading the document, so questions reuse its wording. On MIRAGE, BM25 is the weakest retriever. So the dataset choice decides whether BM25 is a ceiling or a floor.
3. **Headroom is large on both.** The generator never abstains; its No-Context answers are confident and wrong (1 abstention-like answer in 100). RepLiQA shows no sign the 2026 generator saw the 2025 split: No-Context recall is 0.15 on fictional content. MIRAGE's No-Context score is near zero even on its NQ slice (0/25 containment), because MIRAGE kept only queries a similar 8B generator couldn't answer without context. That headroom is partly built into the dataset.
4. **50 queries can't see retrieval in the answers.** bge-base retrieves best among the embedding models on RepLiQA but has the lowest token recall of them (0.50 vs 0.58 for bge-small). That is well inside the noise. With an SD of 0.40–0.47 for paired differences, a paired test at α = .05 and 80% power needs about **500 queries for a 0.05 difference** (7.85 × 0.40² / 0.05² ≈ 502), or about 690 at SD 0.47. So ~500 queries is a floor. On MIRAGE, per-query difficulty barely matters (ICC ≈ 0.02); on RepLiQA it matters somewhat (≈ 0.26).
5. **Cheap metrics are weak on RepLiQA.** Its reference answers are sentences, so containment is almost always 0 (Oracle 0.22). Token recall works better, but a judge or a better reference-based metric is needed there. On MIRAGE's short answers, containment works (Oracle 0.88); it misses partially correct lists (e.g. "French Guiana" for "Suriname and French Guiana").
6. **Generator speed.** It's about 3–4 s per call at a ~1.2–1.3k-token prompt: 367–391 tokens/s prompt processing and 34–39 tokens/s generation on Vulkan. That is well below the research's extrapolation of about 1,050 tokens/s for prompts. Extrapolated to the full workload:
   - about 12.6 h for 6.5k generations;
   - about **62 h for 20k judge calls** with a same-size judge.

   The judge is the bottleneck.
7. **Repeatability holds.** At temperature 0 with seed 42 and one request at a time, 79 of 80 reruns gave identical output.
8. **Stability.** llama-server crashed 4 times in about 770 calls (HTTP 500, "connection forcibly closed"); a retry recovered each time. Three crashes happened while a CPU embedding job ran alongside and memory was tight; one happened without. The harness needs retries, and must not run embedding and generation together on this machine.
9. **Embedding speed on this CPU, in this Python environment:**

   | Embedding model | chunks/s |
   |---|---|
   | MiniLM-L6 | 49–53 |
   | bge-small | 18–19 |
   | bge-base | 5.3 |

   **Newer architectures were unusably slow:**
   - granite-embedding-small-r2 (ModernBERT): 0.1 chunks/s.
   - Qwen3-Embedding-0.6B: 194 s for 2 chunks.

   Switching attention to eager didn't help. The likely cause is the local Python stack (torch 2.4.1 CPU with transformers 5.7), not the embedding models themselves; that is unverified. Qwen3-Embedding-4B is not feasible in this environment, and the pilot couldn't test a strong modern embedding model.

## Implications for the map

- **[Which dataset and corpus does the experiment use?](https://github.com/LorexGitHub/retrieval-arena/issues/11):**
  - Both candidates pass the pilot.
  - RepLiQA: clean headroom and no contamination, but BM25 sits above every embedding model, and its sentence answers need a judge.
  - MIRAGE: embedding models beat BM25, short answers suit cheap metrics, and a larger corpus; but its queries were selected for failing without context, and it has Wikipedia contamination.
  - Using both, one as primary and one as replication, is an option.
- **[Which embedding models form the roster?](https://github.com/LorexGitHub/retrieval-arena/issues/12):**
  - The weak-to-strong spread is visible even within the BERT family.
  - Before any modern embedding model (ModernBERT, Qwen3, jina-v5, harrier) enters the roster, the embedding runtime needs a working fast path. The fidelity check against Python reference vectors also needs a fixed Python environment.
  - Embedding time grows about 10× from bge-small to bge-base on CPU.
- **[Which generator and judge, served how?](https://github.com/LorexGitHub/retrieval-arena/issues/14):**
  - Qwen3.5-9B works as the generator: GPU-resident, repeatable, and it doesn't abstain.
  - A same-size local judge costs about 62 h for 20k calls.
  - Cheaper routes: fewer judge calls per trial, cheap metrics where the answers are short, or the hosted judge fallback.
- **[How is answer quality scored?](https://github.com/LorexGitHub/retrieval-arena/issues/15):** containment fails on sentence-style reference answers. The primary outcome needs a judge, or a metric that handles long references, for RepLiQA.
- **[What is the analysis plan?](https://github.com/LorexGitHub/retrieval-arena/issues/18):** paired SD ≈ 0.4–0.47 and ICC ≈ 0.02–0.26 are the inputs for the power argument; ~500 queries is the minimum.
- **"Run budget and power"** (not yet specified): about 500–700 queries per dataset are needed. At ~3.5 s per generation, 700 queries × 6 conditions ≈ 4 h of generation per dataset, before judging.

## Caveats

- This is a throwaway probe. RepLiQA was chunked into fixed 250-word windows, and gold chunks were matched by token overlap with the `long_answer` (1.7 gold chunks per query on average).
- Only BERT-family embedding models were tested, plus BM25 through bm25s (Lucene-style scoring, k1 = 0.9, b = 0.4), not through Anserini.
- The generator is a stand-in, not the chosen one. Generation used 50 queries, and answer quality was scored with cheap reference-based metrics only.
- MIRAGE's first BM25 run and first answers used a different query sample (a bug in the probe). They were discarded and rerun; the numbers above all use one consistent sample.
