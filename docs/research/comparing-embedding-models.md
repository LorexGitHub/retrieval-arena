# How do we decide that one embedding model is better than another in a RAG pipeline?

No ticket; requested in chat. Researched 2026-10-03 against the papers themselves (arXiv, ACL Anthology, ICLR/NeurIPS proceedings, CEUR-WS, JMLR, Springer), MTEB source code at tag 2.19.3, the FAISS wiki, the sentence-transformers, ranx and ir_measures docs, the FDA non-inferiority guidance, and the MTEB Arena vote dataset. Labels in square brackets point to the Sources list.

## Question

1. What does "better" mean in a RAG pipeline: retrieval quality against gold chunks, answer quality with a fixed generator, headroom share, or faithfulness? When do the retrieval ranking and the answer-quality ranking of two embedding models disagree?
2. What must be held fixed in a controlled comparison, and what confounds it? How does MTEB run retrieval?
3. Which retrieval metric and cutoff fit when the generator gets k chunks? How are several gold chunks and unjudged chunks handled?
4. What is the statistical decision rule? How many queries are needed? Practical vs statistical significance, and "B is as good as A but cheaper"? What is the minimum detectable difference at n = 250, 500 and 1,000, with and without a correction for 45 pairs, and what does the pilot's ICC mean?
5. How do we decide across datasets, metrics and k?
6. Is arena-style pairwise preference a valid alternative to pointwise scoring here?
7. How do papers report quality against cost?

## Answer

**Decision procedure for this harness.** Each step names its source paper.

1. **Fix everything except the embedding model.**
   - Fix the corpus, the chunking, k, the prompt, the generator and its decoding.
   - Never let chunk length follow the embedding model. BES4RAG does, and that confounds its comparison (Canale et al., CLiC-it 2025 [bes4rag]).
   - Use exact search, as MTEB does with brute-force scores and `torch.topk` [mteb-search].
   - Use each embedding model's own prompts, pooling, normalization, similarity function and maximum length ([mteb-st-wrapper]; [embedding-runtime.md](embedding-runtime.md)).
   - Break ties by score, then chunk ID (Lin & Yang, SIGIR 2019 [lin-yang]; [mteb-metrics]).
2. **Primary outcome: judge-scored answer quality per trial.**
   - Retrieval metrics are diagnostics, not the criterion. The thesis tests whether they predict answer quality, so they cannot also define "better" (inference).
   - Headroom share rescales the same difference ([statistics.md](statistics.md) §5).
   - Faithfulness is undefined for No-Context ([judging.md](judging.md)).
3. **Retrieval metrics at the generator's k.** BERGEN uses "Recall@5, as this reflects the number of passages used as context to the LLM" (Rau et al., Findings of EMNLP 2024 [bergen]). Hit@k is the natural primary retrieval metric.
4. **Test.** Use the paired per-query difference: a paired t-test or randomization test, plus a query-bootstrap CI ([statistics.md](statistics.md) §4: Smucker et al., CIKM 2007; Urbano et al., SIGIR 2019).
5. **Correction.** Apply Holm over the 45 pairs of the 10 embedding models, per outcome and dataset ([statistics.md](statistics.md) §4). Ignoring multiple testing understates p-values in IR experiments (Carterette, ACM TOIS 2012 [carterette-2012]).
6. **Pre-register a smallest effect size of interest (SESOI)**, e.g. 0.05 on a 0–1 scale (suggestion; ≈ 10% of RepLiQA's and ≈ 6% of MIRAGE's pilot headroom, computed). The concept comes from Lakens, Scheel & Isager, AMPPS 2018 [lakens-2018]. Verdicts:
   - **better**: Holm p < .05 and the 95% CI lies above 0;
   - **equivalent**: the 90% CI lies inside ±SESOI (TOST);
   - **non-inferior**: the 95% CI of A − B lies below +SESOI, as in the FDA's non-inferiority logic (FDA guidance 2016 [fda-ni]);
   - otherwise **inconclusive**.
7. **Queries.** With the pilot's SD of paired differences (0.40 RepLiQA, 0.47 MIRAGE), detecting 0.05 at α = .05 and 80% power needs ≈ 505–696 queries. Under a 45-pair Bonferroni/Holm worst case it needs ≈ 1,083–1,493 (computed with Sakai's formula, IRJ 2016 [sakai-2016]).
8. **Datasets.** Decide per dataset and never average raw scores across datasets (Demšar, JMLR 2006 [demsar]).
   - With 2 datasets, rank tests have no power: Demšar's rule of thumb is N > 10.
   - Make one dataset primary and the other a replication. Call an embedding model better overall only on sign agreement (suggestion).
9. **Cost tie-breaker.** Among embedding models that are equivalent or non-inferior to the best, prefer fewer parameters, a smaller dimension and faster embedding. These are the fields MTEB records (Chung et al., arXiv 2025 [mteb-maint]).

**In plain words:**
- **"Better" means better answers from the same generator on the same queries.**
  - Better retrieval usually gives better answers on average (BERGEN [bergen]; Ru et al., RAGChecker, NeurIPS 2024 D&B [ragchecker]).
  - The two can still diverge. A stronger retriever's hard negatives hurt more (Jin et al., ICLR 2025 [jin-iclr25]).
  - Answers saturate once retrieval recall reaches about 0.5 (Leto et al., NeurIPS 2024 workshop [leto]).
- **At ~500 queries, 0.05 is at the edge of detection** without correction, and below it with a 45-pair correction (computed).
  - Voorhees & Buckley found topic-set error rates "larger than anticipated" (SIGIR 2002 [voorhees-buckley]).
- **Pairwise arena judging should not be primary here.** Pairwise preferences flip in ~35% of cases under distractor features, against 9% for absolute scores (Tripathi et al., COLM 2025 [tripathi]). Over 45 pairs it costs 4.5× the judge calls, or 9× with a position swap (computed). It also yields no per-trial score (inference).
- **MTEB Arena left no paper**, only an unavailable Space and a vote dump [mteb-arena-space], [mteb-arena-votes].

## Findings

### 1. What "better" means, and when the rankings disagree

| Criterion | Measures | Limitation for this decision |
|---|---|---|
| Hit/Recall/MRR/nDCG@k against gold chunks | Gold chunk in the top k | Per query, it predicts answer quality only weakly: Kendall τ 0.18–0.22 on NQ (Salemi & Zamani, SIGIR 2024 [erag]; [prior-work.md](prior-work.md)) |
| RAGChecker claim recall / context precision | Share of reference-answer claims entailed by the chunks; share of chunks with ≥ 1 such claim ("\|{r-chunk_j}\|/k") [ragchecker] | Judge call per chunk; needs no gold chunk |
| eRAG / UDCG | Retrieval scored by downstream utility [erag], [udcg] | Expensive; out of scope ([prior-work.md](prior-work.md)) |
| **Answer quality, fixed generator** | Reference-based correctness | Needs a validated judge ([judging.md](judging.md)) |
| Headroom share | The answer-quality difference rescaled by Oracle − No-Context | Same sign and significance as the difference ([statistics.md](statistics.md) §5) |
| Faithfulness | Answer claims supported by the context | Undefined for No-Context ([judging.md](judging.md)) |

**Better retrieval gives better answers on average:**
- **BERGEN.** On NQ, Recall@5 is 0.531 (BM25), 0.709 (+reranker), 0.799 (SPLADE-v3) and 0.833 (+reranker), and LLMeval rises with it (Fig. 4). The authors: "it is crucial to employ SoTA retrieval systems … Reranking has been often overlooked and should be used" [bergen].
- **RAGChecker** (Table 3; k = 20, 300-token chunks), BM25 → E5-Mistral [ragchecker]:
  - claim recall 74.0 → 83.5 and context precision 52.3 → 61.8;
  - overall F1 rises for all four generators (GPT-4 50.3 → 52.7, Llama3-8B 42.1 → 45.0, Llama3-70B 46.3 → 50.2, Mixtral 42.9 → 45.7).
- **Cuconasu et al.** BM25 beats Contriever on both answer recall and accuracy (SIGIR 2024 [cuconasu]; [prior-work.md](prior-work.md)).

**When the rankings can disagree:**

| Mechanism | Evidence |
|---|---|
| A stronger retriever's hard negatives | "This degradation is more pronounced using a retriever (e5) that exhibits higher recall@k on NQ compared to BM25" (Fig. 1 caption); "LLMs struggle more with hard negatives from stronger retrievers" (NQ, PopQA; Gemma-7B/2-9B, Mistral-Nemo-12B, Gemini-1.5-Pro) [jin-iclr25] |
| More recall brings more noise | "As retriever claim recall increases, all generators become more sensitive to such noise"; GPT-4's noise sensitivity in relevant chunks rises 26.2 → 28.9 [ragchecker] |
| Distractors | Llama2-7B Oracle accuracy 0.564 → 0.363 with 4 distractors [cuconasu]. At equal classic-metric scores, distractor strength moves accuracy by up to 9 points [udcg] |
| Saturation | Correctness plateaus at 5–10 documents and a retrieval recall of about 0.5 [leto]. Retrieval gains above that need not reach the answers (inference) |
| Incomplete gold labels | Answer-containment labels roughly double eRAG's τ [erag]. Unlabelled answer-bearing chunks count as misses ([prior-work.md](prior-work.md)) |
| Position in the context | "performance is often highest when relevant information occurs at the beginning or end" (Liu et al., TACL 2024 [lost-middle]). UDCG finds the position effect marginal [udcg] |
| Dataset and k | The best embedding model changes by dataset, and an 8B generator degrades at high k [bes4rag] |
| Noise at small n | Pilot, 50 queries: bge-base retrieves best but has the lowest token recall of the embedding models ([pilot.md](pilot.md)) |

**What the criterion should be.**
- BERGEN and RAGChecker headline the answer metric and use the retrieval metrics as diagnostics [bergen], [ragchecker].
- UDCG argues that classic metrics "presume sequential document examination by humans" and miss harmful distractors [udcg].
- None of them gives a rule for choosing between two embedding models. The procedure above is my synthesis (inference).

### 2. The controlled comparison

| Factor | Hold fixed | Why (source) |
|---|---|---|
| Corpus, chunking | One chunking per dataset ([CONTEXT.md](../../CONTEXT.md)) | BES4RAG sets passage length to each embedding model's maximum token length [bes4rag]. Granularity changes retrieval and downstream QA (Chen et al., *Dense X Retrieval*, EMNLP 2024 [densex]) |
| k | Same k for all conditions | Correlations fall with k [erag]. Where answers peak differs by retriever [jin-iclr25] |
| Prompt, generator, decoding | One template; temperature 0; fixed seed; serial requests | "accuracy variations up to 15% across naturally occurring runs" under "deterministic" settings (Atil et al., arXiv 2024/25 [atil]). The pilot reproduced 79/80 outputs ([pilot.md](pilot.md)) |
| Search | Exact (flat) | FAISS `IndexFlat*` is exact; IVF/HNSW compare "only a fraction of the database" [faiss-indexes]. Search recall@10 of 0.7 costs 2–3% of gold-document recall [leto], but adds a second difference between conditions (inference) |
| Prompts | Each embedding model's own | MTEB resolves the prompt by task + prompt type, then task, then task type, then prompt type ("query or passage") [mteb-st-wrapper]. Missing prompts plausibly hurt Qwen3, Harrier and BGE before ([embedding-runtime.md](embedding-runtime.md)) |
| Pooling, normalization, truncation, dtype | Each embedding model's own config, fp32 | Pitfalls in [embedding-runtime.md](embedding-runtime.md) §1–2 |
| Similarity | Each embedding model's own | "Models tuned for cosine-similarity will prefer the retrieval of shorter passages, while models for dot-product will prefer the retrieval of longer passages" [sbert-models]. MTEB calls the encoder's own `similarity` [mteb-st-wrapper] |
| Ties | Score, then chunk ID | trec_eval "sorts the documents by score, breaking ties internally"; effects reach P@30 0.0058 on tweets [lin-yang]. MTEB sorts by (score, doc id), descending, to "match pytrec_eval" [mteb-metrics] |

**MTEB's protocol (tag 2.19.3).**
- **Search.** `self.model.similarity(...)` over corpus chunks of 50,000, then `torch.topk`. FAISS is not the default; `index_backend` is optional [mteb-search].
- **Prompts.** Queries are encoded with `PromptType.query`, documents with `PromptType.document` [mteb-search].
- **Cutoffs and depth.** `k_values` = (1, 3, 5, 10, 20, 100, 1000), and the search depth is the maximum, 1000 [mteb-abstask].
- **Metrics.** They come from `pytrec_eval`, with MRR computed separately [mteb-metrics]. nDCG@10 is the headline ([mteb-paper]; [model-validation.md](model-validation.md)).
- **What MTEB lacks.** It has no generator and reports one run with no variance ([model-validation.md](model-validation.md)).

### 3. Metrics and cutoffs

| Metric | Definition | Use here |
|---|---|---|
| Hit@k (Success@k) | "1 if a document with at least rel relevance is found in the first cutoff documents, else 0" [ir-measures] | Did the generator see a gold chunk at all? |
| Recall@k | "fraction of relevant documents … retrieved by rank k" [ir-measures] | Differs from Hit@k only for multi-gold queries |
| Precision@k | r/n [ranx-metrics] | Share of non-gold context; relevant to distractors (inference) |
| MRR@k | "multiplicative inverse of the rank of the first retrieved relevant document" [ranx-metrics] | Only useful if position matters ([lost-middle] vs [udcg]) |
| nDCG@k | rel_i / log₂(i+1), normalised by the ideal DCG [ranx-metrics]; Järvelin & Kekäläinen, ACM TOIS 2002 [jarvelin] | Rank-redundant with MRR@k for one gold chunk ([statistics.md](statistics.md) §1) |

- **Cutoff = the generator's k** [bergen]. A gold chunk below k never reaches the generator. MTEB's nDCG@10 is therefore not the RAG metric unless k = 10 (inference).
- **Several gold chunks.** Hit@k needs one gold chunk, Recall@k counts all of them, and nDCG's ideal DCG uses all of them [ranx-metrics].
  - The RepLiQA pilot averaged 1.7 gold chunks per query, because answers were split across 250-word windows. MIRAGE mostly has 1–2 ([pilot.md](pilot.md), [qa-datasets.md](qa-datasets.md)).
- **Unjudged chunks.** Standard metrics count them as non-relevant. Three remedies exist:
  - *bpref.* Buckley & Voorhees found that measures were "not robust to substantially incomplete relevance judgments" and introduced bpref (SIGIR 2004 [bpref]). It ignores unjudged documents [ir-measures].
  - *Condensed lists.* Sakai removes unjudged documents before scoring ("Alternatives to Bpref", SIGIR 2007 [sakai-2007]). "Q′, nDCG′, and AP′ outperform both bpref and Rank-Biased Precision" (Sakai & Kando, Information Retrieval 2008 [sakai-kando]).
  - *Judged@k.* This reports the "Percentage of results in the top k … that have relevance judgments" [ir-measures].
- **What applies here.** RepLiQA labels only positives, so condensed lists would keep only the gold chunks and do not apply (inference). MIRAGE labels positives and negatives in each query's 5-chunk pool, so Judged@k is meaningful there ([qa-datasets.md](qa-datasets.md)). Run answer containment [erag] or claim entailment [ragchecker] as a second relevance label for a sensitivity analysis (suggestion).

### 4. The statistical decision rule

**Restated** from [statistics.md](statistics.md) §4–6: paired t-test or randomization test on per-query differences, a query-bootstrap CI, Holm per family, and TOST for "no difference".

**(a) How many queries.**
- **Voorhees & Buckley (SIGIR 2002)** derived error rates from TREC results as a function of topic set size and observed difference. They computed them directly up to 25 topics and extrapolated beyond. "The error rates found are larger than anticipated … especially if few topics are used" [voorhees-buckley].
- **Webber, Moffat & Zobel (CIKM 2008)** [webber]. As Sakai describes the paper, it "advocated the use of statistical power in IR evaluation" and added topics "one by one while checking to see if the desired power is achieved". It estimated variance by "taking the 95th percentile of the observed score delta variance from past data" [sakai-2016].
- **Sakai, "Topic set size design" (IRJ 2016)** sizes test collections from the paired t-test, ANOVA or a CI width, using variances from past data [sakai-2016]. Paired t-test, in the usual notation:

  n ≈ ((z₁₋α/₂ + z₁₋β) · σ_d / δ)² + z²₁₋α/₂ / 2

  Sakai sets σ_t² = σ_X² + σ_Y², which ignores the correlation within a query [sakai-2016]. The pilot measured σ_d directly, so I use that (inference).

**(b) Practical vs statistical significance.**
- Significance says only that the difference is not zero. A SESOI says which difference matters. TOST can "reject the presence of a smallest effect size of interest" [lakens-2018].
- "B is as good as A but cheaper" is **non-inferiority**. The FDA wants to show the new treatment is "not materially worse than the control"; "If the upper bound is less than M, non-inferiority … is established" [fda-ni]. It is one-sided, so it is cheaper than TOST (inference).

**(c) Minimum detectable difference (computed).**

δ = (z₁₋α/₂ + z₁₋β) · σ_d / √n, with power 0.8 (z = 0.842).
- Unadjusted: α = .05 (z = 1.960).
- 45 pairs: α = .05/45 (z = 3.261). That is Holm's first-step threshold, so it is Holm's worst case.
- Exact noncentral-t values differ by at most 0.0015.
- σ_d is the SD of paired token-recall differences from [pilot/summary.md](pilot/summary.md).

| σ_d (pilot) | n = 250 | 500 | 1,000 | 250, 45 pairs | 500, 45 pairs | 1,000, 45 pairs |
|---|---|---|---|---|---|---|
| 0.327 (minilm − BM25, RepLiQA) | 0.058 | 0.041 | 0.029 | 0.085 | 0.060 | 0.042 |
| **0.40 (RepLiQA)** | 0.071 | **0.050** | 0.035 | 0.104 | **0.073** | 0.052 |
| **0.47 (MIRAGE)** | 0.083 | **0.059** | 0.042 | 0.122 | **0.086** | 0.061 |

Queries for δ = 0.05 (computed): 505 / 696 unadjusted, 856 / 1,181 for 10 planned tests, and 1,083 / 1,493 for 45 pairs (σ_d 0.40 / 0.47).

- **The pilot SD is uncertain.** With n = 50, the 95% CI of σ_d is about 0.33–0.50 and 0.39–0.59 (computed, χ² interval). Planning at the upper bound, as Webber et al. did, gives 782 and 1,079 queries for δ = 0.05 unadjusted (computed).
- **Equivalence and non-inferiority cost about the same.** With a true difference of 0, a 0.05 margin and 80% power: TOST needs 549 / 757 queries, and non-inferiority (one-sided α = .025) needs 503 / 694 (computed).
- **A binary judge changes σ_d.** For 0/1 outcomes, σ_d = √(p_disc − δ²), where p_disc is the share of queries on which the two answers disagree. So σ_d 0.40–0.47 corresponds to 16–22% discordant queries (computed). Re-estimate it with the chosen judge.

**(d) What the pilot's ICC means.**
- Under compound symmetry, Var(d) = 2σ²(1 − ICC): pairing removes a share ICC of the variance (standard algebra).
- **RepLiQA, ICC 0.26.** Pairing shrinks the minimum detectable difference to √0.74 ≈ 0.86 of an unpaired design (computed).
- **MIRAGE, ICC 0.02.** Pairing barely helps; nearly all variance is within query.
- **The ICC was computed over all conditions, anchors included.** So the measured σ_d is the better planning input (inference).
- The within-query R² is capped at 1 − ICC ([statistics.md](statistics.md) §3). On MIRAGE that cap is ≈ 0.98.

### 5. Across datasets, metrics and k

| Aggregation | Source | Caveat |
|---|---|---|
| Mean over datasets (MTEB) | [mteb-paper] | "biased towards tasks with many datasets" [mteb-paper]. Errors across domains may not be "commensurable" [demsar] |
| Borda count (MMTEB): each task "as a preference voter" | [mmteb-paper], after Colombo et al., NeurIPS 2022 [colombo] | Mean aggregation "can be problematic when the metrics are on a different scale" [colombo] |
| Mean rank + Friedman/Nemenyi | Demšar, JMLR 2006 [demsar] | Needs "N > 10 and k > 5". A vs B "depends also on the performance of the other algorithms" (Benavoli et al., JMLR 2016 [benavoli]) |
| Win/tie/loss (sign test) | [demsar]: each "should win on approximately N/2 out of N data sets" | Needs many datasets |
| Meta-analysis of effect sizes | Soboroff, CIKM 2018 [soboroff-2018] | With 2 datasets, the between-dataset variance is not estimable (inference) |

- **Pre-register.** Preregistration is "specifying what you are going to do, and what you expect to find … before carrying out the study" (van Miltenburg et al., NAACL 2021 [vanmiltenburg]). Fix in advance (suggestion):
  - the primary dataset;
  - the generation metric;
  - the retrieval metric and its cutoff;
  - the comparison family;
  - the SESOI.
- **k.** The best embedding model can change with k [bes4rag]. Decide at one fixed k and keep any k sweep descriptive (suggestion).
- **Datasets can disagree.** BM25 is above every embedding model on RepLiQA and below them on MIRAGE ([pilot.md](pilot.md)). Without sign agreement, report "better on dataset X" (suggestion).

### 6. Pairwise-preference ("arena") comparison

| Arena | Compared | Aggregation | Validation |
|---|---|---|---|
| **MTEB Arena** | Retrieval results of two embedding models (also clustering, STS); human left/right/tie votes | Not documented | **No paper found.** The Space says it is "unavailable due to resource limitations". Votes: 4,094 retrieval, 340 clustering and 340 STS battles, over a Wikipedia corpus in the sample rows [mteb-arena-space], [mteb-arena-votes]. *Maintaining MTEB* does not mention it [mteb-maint] |
| **Chatbot Arena** (Chiang et al., ICML 2024) | Human votes on chatbot answers | Bradley–Terry instead of online Elo ("better for the purpose of statistical estimation"); sandwich CIs; active sampling [chatbot-arena] | 160 battles relabelled by experts: crowd–expert 72.8–83.1%, expert–expert 79.4–89.8%. About 240K votes [chatbot-arena] |
| **RAGElo** (Rackauckas et al., LLM4Eval @ SIGIR 2024) | LLM judge on two RAG agents' answers | Elo; "15 random games between two agents per query"; 500 tournaments [ragelo] | 200 synthetic queries rated by experts: τ ≈ 0.56, ρ ≈ 0.59, on pointwise ratings rather than preferences; the authors urge "due caution" [ragelo] |
| **RAG-QA Arena** (Han et al., EMNLP 2024) | Answer vs human long-form reference, LLM judge | Win rate vs the reference | 700 queries, 3 annotators: Pearson > 0.52, κ > 0.43; order shuffled [rag-qa-arena] |
| **Search Arena** (Miroyan et al., ICLR 2026) | Human votes on search-augmented chatbots | – | About 12,000 votes. Preferences rise with "the number of citations, even when the cited content does not directly support the attributed claims" [search-arena] |

**Is pairwise judging valid here?**
- **Bias.** Pairwise preferences flip in about 35% of cases against 9% for absolute scores [tripathi]. Position and verbosity biases are covered in [judging.md](judging.md).
- **Instability.** Elo "computations exhibit volatility" and transitivity is "not always satisfied" (Boubdir et al., GEM @ EMNLP 2023 [elo-uncovered]).
- **Cost (computed).** 45 pairs × 500 queries = 22,500 judge calls, or 45,000 with a position swap. Pointwise scoring needs 5,000. At the pilot's ≈ 11 s per judge call that is ≈ 141 h against ≈ 16 h ([pilot/summary.md](pilot/summary.md)).
- **Estimand.** A preference belongs to a query × pair, not to a trial. So it cannot be correlated with per-trial retrieval metrics (inference).
- **Use.** Keep pointwise reference-based scoring primary. Use pairwise only as a robustness check on a subset, in both answer orders (suggestion). Per-query wins derived from pointwise scores can still feed a Bradley–Terry leaderboard (inference).

### 7. Cost and efficiency

- **What MTEB records** per entry: `n_parameters`, `memory_usage_mb`, `embed_dim` and `max_tokens` [mteb-maint]. MMTEB's plot sizes points by embedding size [mmteb-paper].
- **MTEB 2023** plots "Performance, speed, and size of produced embeddings" (speed on STS15, one A100) and finds fast, balanced (MiniLM, MPNet) and slow high-quality clusters [mteb-paper].
- **Matryoshka.** MRL gives "up to 14x smaller embedding size" on ImageNet-1K at equal accuracy (Kusupati et al., NeurIPS 2022 [mrl]). EmbeddingGemma's MTEB(eng, v2) Mean (Task) is 69.67 at 768d, 69.18 at 512, 68.37 at 256 and 66.66 at 128 [gemma-card].
- **Approximate search.** Recall@10 of 0.7 gives "only minor decrements in QA performance" [leto]. That is a deployment trade-off, not a thesis factor.
- **Measured here.** Flat float32 indexes take ≈ 64 MB (RepLiQA pilot, 15,660 × 1,024) and ≈ 151 MB (MIRAGE) (computed). Embedding throughput is 49–53, 18–19 and 5.3 chunks/s for MiniLM-L6, bge-small and bge-base ([pilot.md](pilot.md)).
- **No Pareto front.** I found no primary source plotting embedding models' cost against RAG answer quality (absence claim, limited search).

## Implications for the map

- **"What is the analysis plan?"**
  - Adopt the 9 steps above: answer quality as the primary outcome for "which embedding model is better"; SESOI; three-way verdicts; Holm over 45 pairs.
  - A smaller planned family buys power. Ten tests give δ ≈ 0.065 instead of 0.073 at n = 500 (computed).
  - Include the power table.
- **"Run budget and power."**
  - ~500 queries per dataset detects 0.05 only without correction.
  - With 45 pairs, either use ~1,100–1,500 queries or accept δ ≈ 0.07–0.09.
  - Re-estimate σ_d with the real judge and generator on ~100 queries first (suggestion).
- **"What k, metric cutoffs, prompt and answer format?"**
  - Set every retrieval-metric cutoff to the generator's k.
  - Make Hit@k primary, with Recall@k and Precision@k secondary.
  - Report Judged@k on MIRAGE, and an answer-containment sensitivity analysis on RepLiQA.
- **"What is the harness architecture?"**
  - Mirror MTEB: brute force, each embedding model's own prompts and similarity function, ties broken by chunk ID.
  - Log the configuration per embedding model.
  - Store the full top-k with scores.
- **"Which embedding models form the roster?"** Record parameters, dimension, maximum tokens and measured chunks/s for the cost tie-breaker.
- **"How is answer quality scored?"** Pointwise and reference-based; pairwise judging is optional.
- **"Which dataset and corpus?"** One primary dataset plus a replication.

## Open questions and surprises

- **Surprise: a stronger retriever's own hard negatives can hurt answers** [jin-iclr25], [ragchecker]. For this thesis that is the predictive-validity question itself, not a design flaw.
- **Surprise: MTEB Arena cannot be cited as a validated method.** It has no paper; only an unavailable Space and a vote dump remain.
- **Surprise: ~500 queries resolve 0.05 only without correction** (computed). This qualifies the ~500-query floor in [pilot.md](pilot.md).
- **Open:** σ_d comes from token recall, a stand-in generator and 50 queries. The judge's scale will change it.
- **Open:** does position within a k = 5 context matter for the chosen generator ([lost-middle] vs [udcg])? This decides whether MRR@k and nDCG@k add anything over Hit@k.

### Not verified from a primary source

- **Voorhees & Buckley 2002**: full text blocked (ACM 403); only the NIST abstract was read. No specific thresholds are used.
- **Webber et al. 2008**: full text blocked (ACM 403, unimelb bot check). Content comes from Sakai 2016's description; the citation from the Webis IR Anthology.
- **Lakens et al. 2018**: abstract only (login wall).
- **Read via extraction tools; check against the tables before quoting:**
  - RAGChecker Table 3. NS(I)/NS(II) are read as noise sensitivity in relevant/irrelevant chunks.
  - BERGEN Fig. 4. No coefficient is stated.
  - Chatbot Arena's agreement figures. Its tie handling was not found.
- **Venues**: Search Arena's ICLR 2026 comes from the arXiv comments only. Leto et al.'s workshop venue comes from [prior-work.md](prior-work.md).
- **UDCG's** 9-point and position claims come from [prior-work.md](prior-work.md) and were not re-read.
- **Carterette 2012**: only the Crossref abstract was read.
- **MTEB Arena's** aggregation method was not found.
- **Absence claims** rest on the searches made: no MTEB Arena paper; no RAG-quality Pareto front.

## Sources

- [atil] Atil et al., "Non-Determinism of 'Deterministic' LLM Settings", arXiv 2408.04667, v5 2025.
- [benavoli] Benavoli, Corani, Mangili, "Should We Really Use Post-Hoc Tests Based on Mean-Ranks?", JMLR 17(5), 2016.
- [bergen] Rau et al., "BERGEN: A Benchmarking Library for Retrieval-Augmented Generation", Findings of EMNLP 2024.
- [bes4rag] Canale et al., "BES4RAG: A Framework for Embedding Model Selection in Retrieval-Augmented Generation", CLiC-it 2025 (CEUR-WS Vol-4112).
- [bpref] Buckley & Voorhees, "Retrieval Evaluation with Incomplete Information", SIGIR 2004 (NIST record).
- [carterette-2012] Carterette, "Multiple testing in statistical analysis of systems-based information retrieval experiments", ACM TOIS 30(1), 2012.
- [chatbot-arena] Chiang et al., "Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference", ICML 2024.
- [colombo] Colombo et al., "What are the best systems? New perspectives on NLP Benchmarking", NeurIPS 2022.
- [cuconasu] Cuconasu et al., "The Power of Noise: Redefining Retrieval for RAG Systems", SIGIR 2024.
- [demsar] Demšar, "Statistical Comparisons of Classifiers over Multiple Data Sets", JMLR 7, 2006.
- [densex] Chen et al., "Dense X Retrieval: What Retrieval Granularity Should We Use?", EMNLP 2024.
- [elo-uncovered] Boubdir et al., "Elo Uncovered: Robustness and Best Practices in Language Model Evaluation", GEM Workshop @ EMNLP 2023.
- [erag] Salemi & Zamani, "Evaluating Retrieval Quality in Retrieval-Augmented Generation", SIGIR 2024.
- [faiss-indexes] FAISS wiki, "Faiss indexes".
- [fda-ni] U.S. FDA, "Non-Inferiority Clinical Trials to Establish Effectiveness", Guidance for Industry, November 2016.
- [gemma-card] Google, EmbeddingGemma model card.
- [ir-measures] ir_measures documentation, "Measures".
- [jarvelin] Järvelin & Kekäläinen, "Cumulated gain-based evaluation of IR techniques", ACM TOIS 20(4):422–446, 2002.
- [jin-iclr25] Jin et al., "Long-Context LLMs Meet RAG: Overcoming Challenges for Long Inputs in RAG", ICLR 2025 (also arXiv 2410.05983).
- [lakens-2018] Lakens, Scheel, Isager, "Equivalence Testing for Psychological Research: A Tutorial", AMPPS 1(2), 2018.
- [leto] Leto et al., "Toward Optimal Search and Retrieval for RAG", NeurIPS 2024 ATTRIB workshop (arXiv 2411.07396).
- [lin-yang] Lin & Yang, "The Impact of Score Ties on Repeatability in Document Ranking", SIGIR 2019.
- [lost-middle] Liu et al., "Lost in the Middle: How Language Models Use Long Contexts", TACL 12:157–173, 2024.
- [mmteb-paper] Enevoldsen et al., "MMTEB: Massive Multilingual Text Embedding Benchmark", ICLR 2025.
- [mrl] Kusupati et al., "Matryoshka Representation Learning", NeurIPS 2022.
- [mteb-abstask] MTEB 2.19.3 source, `mteb/abstasks/retrieval.py`.
- [mteb-arena-space] MTEB Arena, Hugging Face Space.
- [mteb-arena-votes] `mteb/arena-results` dataset ([size listing](https://datasets-server.huggingface.co/size?dataset=mteb/arena-results)).
- [mteb-maint] Chung et al., "Maintaining MTEB: Towards Long Term Usability and Reproducibility of Embedding Benchmarks", arXiv 2506.21182, 2025.
- [mteb-metrics] MTEB 2.19.3 source, `mteb/_evaluators/retrieval_metrics.py`.
- [mteb-paper] Muennighoff et al., "MTEB: Massive Text Embedding Benchmark", EACL 2023.
- [mteb-search] MTEB 2.19.3 source, `mteb/models/search_wrappers.py`.
- [mteb-st-wrapper] MTEB 2.19.3 source, `mteb/models/sentence_transformer_wrapper.py`.
- [rag-qa-arena] Han et al., "RAG-QA Arena: Evaluating Domain Robustness for Long-form Retrieval Augmented Question Answering", EMNLP 2024.
- [ragchecker] Ru et al., "RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation", NeurIPS 2024 Datasets & Benchmarks ([arXiv HTML](https://arxiv.org/html/2408.08067)).
- [ragelo] Rackauckas, Câmara, Zavrel, "Evaluating RAG-Fusion with RAGElo: an Automated Elo-based Framework", LLM4Eval @ SIGIR 2024 (CEUR-WS Vol-3752; [arXiv](https://arxiv.org/abs/2406.14783)).
- [ranx-metrics] ranx documentation, "Metrics".
- [sakai-2007] Sakai, "Alternatives to Bpref", SIGIR 2007, pp. 71–78.
- [sakai-2016] Sakai, "Topic set size design", Information Retrieval Journal 19(3):256–283, 2016.
- [sakai-kando] Sakai & Kando, "On information retrieval metrics designed for evaluation with incomplete relevance assessments", Information Retrieval 11(5):447–470, 2008.
- [sbert-models] Sentence Transformers documentation, "Pretrained Models".
- [search-arena] Miroyan et al., "Search Arena: Analyzing Search-Augmented LLMs", ICLR 2026 (arXiv comments).
- [soboroff-2018] Soboroff, "Meta-Analysis for Retrieval Experiments Involving Multiple Test Collections", CIKM 2018, pp. 713–722.
- [tripathi] Tripathi et al., "Pairwise or Pointwise? Evaluating Feedback Protocols for Bias in LLM-Based Evaluation", COLM 2025.
- [udcg] Trappolini, Cuconasu et al., "Redefining Retrieval Evaluation in the Era of LLMs", arXiv 2510.21440, 2025.
- [vanmiltenburg] van Miltenburg, van der Lee, Krahmer, "Preregistering NLP research", NAACL 2021, pp. 613–623.
- [voorhees-buckley] Voorhees & Buckley, "The Effect of Topic Set Size on Retrieval Experiment Error", SIGIR 2002 (NIST record).
- [webber] Webber, Moffat, Zobel, "Statistical Power in Retrieval Experimentation", CIKM 2008, pp. 571–580.

[atil]: https://arxiv.org/abs/2408.04667
[benavoli]: https://www.jmlr.org/papers/v17/benavoli16a.html
[bergen]: https://aclanthology.org/2024.findings-emnlp.449
[bes4rag]: https://ceur-ws.org/Vol-4112/14_main_long.pdf
[bpref]: https://www.nist.gov/node/761376
[carterette-2012]: https://doi.org/10.1145/2094072.2094076
[chatbot-arena]: https://arxiv.org/abs/2403.04132
[colombo]: https://arxiv.org/abs/2202.03799
[cuconasu]: https://arxiv.org/abs/2401.14887
[demsar]: https://www.jmlr.org/papers/v7/demsar06a.html
[densex]: https://aclanthology.org/2024.emnlp-main.845
[elo-uncovered]: https://arxiv.org/abs/2311.17295
[erag]: https://arxiv.org/abs/2404.13781
[faiss-indexes]: https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
[fda-ni]: https://www.fda.gov/downloads/Drugs/Guidances/UCM202140.pdf
[gemma-card]: https://ai.google.dev/gemma/docs/embeddinggemma/model_card
[ir-measures]: https://ir-measur.es/en/latest/measures.html
[jarvelin]: https://doi.org/10.1145/582415.582418
[jin-iclr25]: https://proceedings.iclr.cc/paper_files/paper/2025/file/5df5b1f121c915d8bdd00db6aac20827-Paper-Conference.pdf
[lakens-2018]: https://doi.org/10.1177/2515245918770963
[leto]: https://arxiv.org/abs/2411.07396
[lin-yang]: https://arxiv.org/abs/1807.05798
[lost-middle]: https://aclanthology.org/2024.tacl-1.9
[mmteb-paper]: https://arxiv.org/abs/2502.13595
[mrl]: https://arxiv.org/abs/2205.13147
[mteb-abstask]: https://raw.githubusercontent.com/embeddings-benchmark/mteb/2.19.3/mteb/abstasks/retrieval.py
[mteb-arena-space]: https://huggingface.co/spaces/mteb/arena
[mteb-arena-votes]: https://huggingface.co/datasets/mteb/arena-results
[mteb-maint]: https://arxiv.org/abs/2506.21182
[mteb-metrics]: https://raw.githubusercontent.com/embeddings-benchmark/mteb/2.19.3/mteb/_evaluators/retrieval_metrics.py
[mteb-paper]: https://aclanthology.org/2023.eacl-main.148
[mteb-search]: https://raw.githubusercontent.com/embeddings-benchmark/mteb/2.19.3/mteb/models/search_wrappers.py
[mteb-st-wrapper]: https://raw.githubusercontent.com/embeddings-benchmark/mteb/2.19.3/mteb/models/sentence_transformer_wrapper.py
[rag-qa-arena]: https://aclanthology.org/2024.emnlp-main.249
[ragchecker]: https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract-Datasets_and_Benchmarks_Track.html
[ragelo]: https://ceur-ws.org/Vol-3752/paper6.pdf
[ranx-metrics]: https://amenra.github.io/ranx/metrics/
[sakai-2007]: https://doi.org/10.1145/1277741.1277756
[sakai-2016]: https://link.springer.com/article/10.1007/s10791-015-9273-z
[sakai-kando]: https://link.springer.com/article/10.1007/s10791-008-9059-7
[sbert-models]: https://sbert.net/docs/sentence_transformer/pretrained_models.html
[search-arena]: https://arxiv.org/abs/2506.05334
[soboroff-2018]: https://doi.org/10.1145/3269206.3271719
[tripathi]: https://arxiv.org/abs/2504.14716
[udcg]: https://arxiv.org/abs/2510.21440
[vanmiltenburg]: https://aclanthology.org/2021.naacl-main.51
[voorhees-buckley]: https://www.nist.gov/node/707561
[webber]: https://doi.org/10.1145/1458082.1458158
