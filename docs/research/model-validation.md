# How do papers validate embedding models and RAG pipelines, on which datasets, and can synthetic data stand in?

No ticket; requested in chat. Researched 2026-10-03 against the papers themselves (arXiv abs/HTML/PDF, ACL Anthology PDFs, NeurIPS proceedings PDFs), Hugging Face model and dataset cards, the official MTEB repository and the MTEB maintainers' RTEB post. Labels in square brackets point to the Sources list at the end.

## Question

1. How do the papers behind the roster validate their embedding models? Per embedding model: source document, benchmarks, retrieval tasks, headline metric, zero-shot vs in-domain, handling of train/test overlap, variance or significance, and any downstream RAG/QA validation.
2. How are the benchmarks (BEIR, MTEB, MMTEB, newer ones) built and validated? What are their known validity problems: training on benchmark train splits, incomplete relevance labels, pooling bias?
3. How do RAG evaluation papers validate a whole pipeline? What serves as gold chunk and reference answer, and how was each metric checked against humans?
4. Which datasets recur across these papers, and who wrote their queries, labels and answers?
5. How viable are AI-generated datasets: (a) for training embedding models, (b) for evaluation? And specifically for this thesis, whose unit of analysis is the trial?

## Answer

- **Embedding models are validated almost only by benchmark averages.** Every roster paper reports nDCG@10 averaged over the MTEB or BEIR retrieval tasks, and sometimes MMTEB, CoIR or LongEmbed ([C-Pack][cpack-paper], [GTE][gte-paper], [Granite R2][granite-r2], [Qwen3 Embedding][qwen3emb-report], [jina-v5][jina-v5-report]).
  - None reports variance, seeds or significance tests.
  - None measures answer quality in a RAG pipeline. Granite R2 comes closest: it reports retrieval Recall@5 on the MTRAG benchmark [granite-r2].
  - None of them checks overlap with the test sets. The one counter-example is E5-mistral, which is not on the roster; it ran a string-match contamination check [e5-mistral].
  - Three roster embedding models have no paper. harrier-oss-v1-270m has only a model card and a Bing blog post [harrier-card], [harrier-blog]. all-MiniLM-L12-v2 and all-mpnet-base-v2 have only model cards [minilm-l12-card], [mpnet-card].
- **The benchmarks know they are contaminated.**
  - MTEB "ignore[s] overlap of MTEB datasets with model training datasets" ([Muennighoff et al., EACL 2023][mteb-paper]).
  - MMTEB built MTEB(eng, v2) as a "zero-shot benchmark" by dropping MS MARCO and NQ ([Enevoldsen et al., ICLR 2025][mmteb-paper]). It still contains HotpotQA and FEVER, which some roster embedding models train on [mteb-benchmarks-py], [gte-paper], [qwen3emb-report].
  - The newest answer is RTEB. It keeps 13 of its 32 datasets private, and the MTEB maintainers run them [rteb-blog].
- **Relevance labels are incomplete and lean lexical.**
  - In BEIR's TREC-COVID, 30.6% of DPR's and 31.8% of TAS-B's top-10 were never judged, against 6.4% for BM25 ([Thakur et al., NeurIPS 2021 D&B][beir-paper]).
  - On MS MARCO, crowd workers preferred a neural ranker's unlabelled top passage to the labelled one 43% vs 30% ([Arabzadeh et al.][arabzadeh]).
- **RAG frameworks validate their metrics in one of three ways.** The second is the most common in the papers read (inference). Where a paper reports both, item-level agreement is much lower than system-level agreement [umbrela], [great-nugget].
  1. Correlation with human preferences on a few hundred items. RAGChecker used 280 pairs and reached Pearson 61.93 [ragchecker].
  2. Kendall's τ of system rankings. ARES ranks 9 mock systems [ares]. The TREC 2024 RAG AutoNuggetizer reaches τ 0.727–0.887 at run level [great-nugget].
  3. Judge accuracy against human grades. CRAG's judges reach F1 94.7–98.9% [crag].
- **The datasets that recur are human-written Wikipedia QA**: NQ, HotpotQA, TriviaQA, FEVER, WoW, plus MS MARCO and TREC DL ([KILT][kilt], [BEIR][beir-paper], [BERGEN][bergen], [FlashRAG][flashrag]). They are also in most embedding models' training data.
- **Synthetic training data is the norm.** Qwen3-Embedding generated about 150M pairs with Qwen3-32B [qwen3emb-report]. Harrier used "frontier models such as GPT-5" [harrier-blog], and Granite R2 used Mistral/Mixtral [granite-r2].
- **Synthetic evaluation data preserves system rankings reasonably, but not items.**
  - Fully synthetic TREC DL 2023 gives τ = 0.857 against the human collection ([Rahmani et al., SIGIR 2024][rahmani-2024]). UMBRELA's GPT-4o labels give τ = 0.87–0.94 ([Upadhyay et al. 2024][umbrela]).
  - Item-level agreement is only κ = 0.24–0.50 [rahmani-2024], [umbrela].
  - The same qrels flag 54–94% of human-non-significant system pairs as significant ([Otero et al., SIGIR 2025][otero-2025]).
  - Synthetic questions are easier and lexically closer to their source ([Rahmani][rahmani-2024], [van Elburg et al. 2025][van-elburg], [Kucia & Gawlik, CIKM 2026][kucia-2026]). They are mostly single-fact lookups ([Know Your RAG, COLING 2025][know-your-rag]). Neural retrievers favour LLM-written text ([Dai et al., KDD 2024][dai-2024]).
- **For this thesis, synthetic data is not viable as the primary dataset.** The estimand is a per-trial correlation, and all the positive evidence is about system rankings. Synthetic data is usable as a secondary, clearly labelled set under the recipe in "Implications".
- **Surprise: RepLiQA's BM25 lead has a documented cause.**
  - Question writers saw spaCy summaries of each document, not the full text. They were told to "Use proper nouns and specific details" and to give "enough context within the question to uniquely identify the relevant document" ([Monteiro et al., NeurIPS 2024 D&B][repliqa-paper]).
  - Unique fictional names are exactly what BM25 matches (inference).

## Findings

### 1. How the roster's own papers validate their embedding models

| Embedding model | Source document | Benchmarks and headline retrieval number | Zero-shot / overlap handling | Variance, seeds, significance | Downstream RAG/QA |
|---|---|---|---|---|---|
| all-MiniLM-L12-v2, all-mpnet-base-v2 | HF model cards only [minilm-l12-card], [mpnet-card] | sbert.net reports "Sentence Embeddings (14 datasets)" and "Semantic Search (6 datasets)" and points to the MTEB leaderboard [sbert-models]. MTEB(eng, v2) Retrieval 45.46 / 46.59, partial (7/10 tasks) ([embedding-runtime.md](embedding-runtime.md)) | Not discussed. The training data includes MS MARCO (9.1M pairs), NQ (100.2K), SQuAD 2.0, TriviaQA and PAQ (64.4M) [mpnet-card]. MMTEB attributes their drop on MTEB(eng, v2) to training "on MS MARCO and Natural questions, which were removed" [mmteb-paper] | none | none |
| bge-small/base/large-en-v1.5 | C-Pack, Xiao et al., SIGIR 2024 [cpack-paper]; model card [bge-card] | MTEB English, 56 datasets. Average 62.17 / 63.55 / 64.23; Retrieval (15 datasets) 51.68 / 53.25 / 54.29 [cpack-paper], [bge-card] | Not discussed. English data is "200M text pairs" with no named sources [cpack-paper] | none [cpack-paper] | none |
| gte-small | Li et al., *Towards General Text Embeddings…*, arXiv 2023 [gte-paper]; card [gte-card] | MTEB (56 datasets), BEIR (nDCG@10), CodeSearchNet [gte-paper]. Card: average 61.36, Retrieval (15) 49.46 [gte-card] | Fine-tunes on MS MARCO, NQ, TriviaQA, WebQuestions, HotpotQA, SNLI/MNLI, FEVER and Quora [gte-paper]. Only a general mention of "data contamination" from web pre-training | none | none |
| granite-embedding-small-english-r2 | *Granite Embedding R2 Models*, IBM, arXiv Aug 2025 [granite-r2]; card [granite-card] | MTEB-v2 retrieval (10 tasks) 53.9 nDCG@10; CoIR 53.4; MLDR 40.1; LongEmbed 61.9; Table IR 75.5; MTRAG Recall@5 48.9 [granite-r2]. The card's figures differ slightly (e.g. MTRAG 48.1, BEIR 15 datasets 50.9) [granite-card] | "We *do not use* the popular MS-MARCO retrieval dataset … due to its non-commercial license" [granite-card]. NQ is listed. Synthetic data comes from Mistral-7B-Instruct and Mixtral-8x22B [granite-r2]. No overlap analysis found | none | Retrieval only: MTRAG Recall@5. No answer quality [granite-r2] |
| harrier-oss-v1-270m | **Model card plus a Bing blog post (2026-04-07); no paper or report** [harrier-card], [harrier-blog] | Multilingual MTEB v2 mean 66.5 [harrier-card]. Only 3/10 English v2 retrieval tasks are in the results repo ([embedding-runtime.md](embedding-runtime.md)) | Training data undisclosed: ">2 billion weakly-supervised" examples, ">10 million" fine-tuning examples, synthetic data from "frontier models such as GPT-5", and distillation from the larger Harrier [harrier-blog] | none | none |
| Qwen3-Embedding-0.6B | *Qwen3 Embedding* tech report, Zhang et al., arXiv June 2025 [qwen3emb-report] | MMTEB 64.33; MTEB eng v2 Retrieval 61.83; CMTEB 66.33; MTEB-Code 75.41 [qwen3emb-report] | Not discussed. About 150M synthetic pairs from Qwen3-32B, filtered at cosine > 0.7 to about 12M. Labelled data includes MS MARCO, NQ, HotpotQA, MIRACL, MLDR and others [qwen3emb-report] | none | none |
| jina-embeddings-v5-text-small | Akram et al., *jina-embeddings-v5-text: Task-Targeted Embedding Distillation*, arXiv Feb 2026 [jina-v5-report]; card [jina-v5-card] | MTEB English v2: average 71.7, retrieval 60.1. MMTEB: report v1 67.0, card 67.7. Also RTEB (public), BEIR and LongEmbed [jina-v5-report], [jina-v5-card] | No mention of overlap or zero-shot found. Trained on ">300 datasets", with "LLM-generated queries" for long-context data. Distilled from Qwen3-Embedding-4B on Qwen3-0.6B-Base [jina-v5-report], [jina-v5-card] | none found | none |
| *Contrast, not on the roster:* E5-mistral | Wang et al., ACL 2024 [e5-mistral] | MTEB 66.6; BEIR 56.9 | Ran a "string match based analysis between the test set and our training set" and found no "substantial contamination risks" [e5-mistral] | – | – |

Notes:
- **One validation pattern.** Each paper reports one run per model and averages over many datasets. MTEB justifies ignoring overlap with: "As long as enough datasets are averaged, we believe these effects to be insignificant" [mteb-paper]. No paper looks at per-query behaviour.
- **"Zero-shot" belongs to a model, not to a benchmark.** MTEB(eng, v2)'s 10 retrieval tasks include HotpotQAHardNegatives and FEVERHardNegatives [mteb-benchmarks-py]. GTE trains on HotpotQA and FEVER [gte-paper], and Qwen3-Embedding on HotpotQA [qwen3emb-report].
- Contamination with the thesis's datasets is covered in [qa-datasets.md](qa-datasets.md). Runtime fidelity (prompts, pooling) is covered in [embedding-runtime.md](embedding-runtime.md).

### 2. How the benchmarks are built and validated

| Benchmark | Construction | Metric | What the authors validated | Known validity problems |
|---|---|---|---|---|
| **BEIR** (Thakur et al., NeurIPS 2021 D&B) [beir-paper] | 18 existing datasets, chosen for diverse tasks, domains, difficulty and "annotation strategies". "Only 8 out of 19 datasets (including MS MARCO) have training data". Zero-shot means trained on MS MARCO, not on the target | nDCG@10, chosen because it handles binary and graded labels | **Annotation selection bias.** They re-judged 980 TREC-COVID pairs. ANCE rose from 0.654 to 0.735; docT5query moved from 0.713 to 0.714 | Labels pooled mostly from lexical systems ("strong lexical bias"). TREC-COVID Hole@10: BM25 6.4%, ANCE 14.4%, DPR 30.6%, TAS-B 31.8%. No significance tests |
| **MTEB** (Muennighoff et al., EACL 2023) [mteb-paper] | 8 task types, 58 datasets, 112 languages; retrieval "reuses datasets and evaluation from BEIR" | nDCG@10 | Nothing statistical. Limitations listed: no long documents, English-only retrieval, task imbalance | "We ignore overlap of MTEB datasets with model training datasets in MTEB scores." No variance or significance |
| **MMTEB** (Enevoldsen et al., ICLR 2025) [mmteb-paper] | More than 500 tasks, 250+ languages. Each task is reviewed by a main contributor and flagged if scores sit near random or near perfect. **MTEB(eng, v2)**: 41 tasks, intended "as a zero-shot benchmark", MS MARCO and NQ removed | nDCG@10; models ranked by Borda count | v2 vs v1 model ranking Spearman 0.90. Retrieval corpora are downsampled to "the top 250 ranked documents per query" pooled from BM25, multilingual-e5-large and e5-Mistral-7B, with at most 1,000 queries, which "showed … no changes in relative rankings" | The downsampled corpora are pools from three specific systems (a new pooling dependence; inference). HotpotQA and FEVER remain in v2 [mteb-benchmarks-py] |
| **MTEB zero-shot flag** (Chung et al. 2025) [mteb-maint] | Model authors annotate their training datasets | z = 1 − n_train / n_total | Shown on the leaderboard as context. Filtering to 100% zero-shot was "too restrictive" | Self-reported. Bge-en-v1.5 and Harrier do not publish their training sets [cpack-paper], [harrier-blog] |
| **RTEB** (MTEB maintainers, HF blog, 2025-10-01) [rteb-blog] | 19 open and 13 private datasets in 20 languages (law, healthcare, finance, code). The private ones are evaluated by MTEB maintainers | NDCG@10 | Motivation: the gap "between their reported scores and their actual performance on new, unseen data". Shown as a chart; the text gives no number | No paper. The private data cannot be inspected |
| **AIR-Bench** (Chen et al., ACL 2025) [airbench] | Fully LLM-generated (GPT-4) queries and hard negatives over real corpora, with LLM and reranker quality control | nDCG@10 | Spearman 0.8211 between model rankings on generated vs real MS MARCO (17 models) | No human check of its own labels; it cites Thomas et al. instead |

**Incomplete labels, beyond BEIR:**
- **MS MARCO** has about one labelled passage per query. On the 6,980 dev queries, a neural ranker's top passage was not the labelled one for 5,112 (73.24%). Crowd workers preferred the ranker's passage in 43% and the label in 30% of cases, which makes the ranker "better than perfect" ([Arabzadeh et al.][arabzadeh]).
- **KILT provenance** for NQ and ELI5 was re-collected on AMT, giving 1.57 and 1.18 Wikipedia pages per instance. Annotators agreed at Cohen's κ = 0.3 and 0.1 ([Petroni et al., NAACL 2021][kilt]). Gold provenance is therefore far from exhaustive.
- **Kendall's τ hides top-heavy errors.** It "equally penalizes errors that occur at any part of the list" ([Yilmaz, Aslam & Robertson, SIGIR 2008][yilmaz-2008]).

### 3. How RAG evaluation papers validate a whole pipeline

| Framework | Gold chunk / reference answer | Meta-evaluation (statistic, n, result) |
|---|---|---|
| **KILT** (Petroni et al., NAACL 2021) [kilt] | 11 datasets over one 2019-08-01 Wikipedia snapshot (5.9M articles). Provenance comes from the original datasets plus AMT for NQ/ELI5; reference answers come from the original datasets | No metric-vs-human study found. KILT scores award downstream points "only … if the R-precision is 1". Provenance κ 0.3 (NQ) and 0.1 (ELI5) |
| **RAGAS** (Es et al., EACL 2024 demo) | Reference-free metrics; WikiEval questions from 50 pages | Pairwise agreement with 2 annotators; faithfulness 0.95. Details in [judging.md](judging.md). **Testset generator:** the docs cite no paper and no validation [ragas-testgen] |
| **ARES** (Saad-Falcon et al., NAACL 2024) [ares] | Synthetic queries from FLAN-T5 XXL, kept only if they "retrieve [their] original passage as the top result". DeBERTa-v3-large judges | 300 human annotations for prediction-powered inference (performance degrades "below about 100-150"). Kendall's τ over 9 mock systems built at 70–90% success in 2.5-point steps. Context/answer relevance: NQ 0.94/1.0 (RAGAS 0.89/0.89); FEVER 0.89/0.78 (RAGAS 0.72/0.61) |
| **eRAG** (Salemi & Zamani, SIGIR 2024) | KILT provenance; downstream EM against reference answers | No human study. Validated by correlation with downstream performance: per-query τ 0.18–0.22 for provenance metrics on NQ, which eRAG raises by 0.168–0.494 ([prior-work.md](prior-work.md)) |
| **RAGChecker** (Ru et al., NeurIPS 2024 D&B) [ragchecker] | 4,162 queries in 10 domains. Short answers extended to long-form with GPT-4 for 6 domains. **No gold chunk**: retriever metrics count reference-answer claims entailed by the retrieved chunks. Llama3-70B extracts and checks | 280 instances with pairwise human preferences, 2 annotators each. Pearson/Spearman: RAGChecker 61.93/60.90; RAGAS 48.31/57.23; TruLens 35.15/33.59; ARES 17.81/16.26 |
| **BERGEN** (Rau et al., Findings EMNLP 2024) [bergen] | 10 QA datasets over KILT Wikipedia in 100-word passages (about 24.8M) | LLMeval (SOLAR-10.7B) validated **against GPT-4, not humans**, by Kendall's τ on NQ, TruthfulQA, WoW and ELI5. Retrieval does not help on TruthfulQA, SciQ, ELI5 or WoW |
| **FlashRAG** (Jin et al., WWW 2025 resource) [flashrag] | Toolkit: 16 methods, "38 benchmark datasets" (35 preprocessed on HF [flashrag-hf]) | No meta-evaluation found in the abstract or dataset card |
| **CRAG** (Yang et al., NeurIPS 2024 D&B) [crag] | 4,409 QA pairs: web questions written by annotators, KG questions from 600+ templates. Up to 50 HTML pages per question plus mock KG APIs. **No chunk-level gold.** Answers are human-verified | Judges vs human grading on the 1,335-question public test set: F1 94.7% (gpt-3.5-turbo) and 98.9% (Llama-3-70B). Scores perfect/acceptable/missing/incorrect as 1/0.5/0/−1 |
| **TREC 2024 RAG** (Pradeep et al., SIGIR 2025) [great-nugget] | Nuggets ("vital"/"okay") from NIST assessors or the GPT-4o AutoNuggetizer, assigned as support/partial/no support | 56 topics, 31 RAG and 14 AG runs. Run-level τ: automatic vs semi-manual 0.887, automatic vs manual 0.727. **Per-topic τ only 0.360–0.539** |
| **TREC 2024 RAG relevance** (Upadhyay et al. 2024) [upadhyay-2024] | UMBRELA (GPT-4o) vs NIST labels; 77 runs from 19 teams | τ of run rankings: nDCG@20 0.890, nDCG@100 0.944, Recall@100 0.929. LLM assistance did not raise agreement. Humans were stricter |
| **LiveRAG** (Carmel et al., SIGIR 2025) [liverag] | 500 DataMorgana-generated questions over Fineweb-10BT; Falcon3-10B fixed | Claude-3.5-Sonnet judge vs manual evaluation of the top 13 teams: Pearson 0.8826 (Borda scores). No verification of the generated Q/A is described |

Judge-validation statistics and their thresholds are in [judging.md](judging.md) and not repeated here.

### 4. Datasets that recur

Fit for the thesis is covered in [qa-datasets.md](qa-datasets.md).

| Dataset | Task | Used by | Queries | Labels / gold | Answers | Size | Known issue |
|---|---|---|---|---|---|---|---|
| NQ | open QA | BEIR, MTEB v1, KILT, eRAG, ARES, BERGEN, FlashRAG, MIRAGE | Human: "real anonymized, aggregated" Google queries [nq] | Human: annotators mark a long answer on one top-5 Wikipedia page [nq] | Human | 307,373 / 7,830 / 7,842 [nq]; BEIR 3,452 q over 2.68M [beir-repo] | Single-page labels, KILT κ 0.3 [kilt]; in most training sets |
| HotpotQA | multi-hop QA | BEIR, MTEB v2 (HN), KILT, eRAG, ARES, BERGEN, FlashRAG | Human, crowd-sourced [hotpotqa] | Human sentence-level supporting facts [hotpotqa] | Human | 113k [hotpotqa]; BEIR 7,405 q over 5.23M [beir-repo] | Multi-hop; in GTE/Qwen3/E5-mistral training [gte-paper], [qwen3emb-report], [e5-mistral] |
| TriviaQA | open QA | KILT, eRAG, BERGEN, FlashRAG, MIRAGE | Human: "trivia enthusiasts" [triviaqa] | **Distant**: evidence "independently gathered" [triviaqa] | Human | ~95k QA pairs [triviaqa] | Generator already knows many answers ([qa-datasets.md](qa-datasets.md)) |
| MS MARCO / TREC DL | passage ranking | BEIR, MTEB v1, UMBRELA, Rahmani, Otero, AIR-Bench | Human: Bing query logs [ms-marco]. **TREC DL 2023 includes 31 LLM/T5-generated queries** [rahmani-2024] | MS MARCO sparse human; TREC DL pooled graded NIST | Human | 8.84M passages [ms-marco]; 6,980 dev q [beir-repo] | Shallow labels [arabzadeh] |
| FEVER | fact checking | BEIR, MTEB v2 (HN), KILT, eRAG, ARES | Human claims from altered Wikipedia sentences [fever] | Human evidence sentences, Fleiss κ 0.6841 [fever] | Labels | 185,445 claims [fever] | In GTE training [gte-paper] |
| SQuAD | reading comprehension | FlashRAG, van Elburg | Human, written "after seeing the passage" [dpr] | Human span | Human | – | High lexical overlap favours BM25 [dpr] |
| TREC-COVID | bio retrieval | BEIR, MTEB v2 | Human topics | Pooled human | – | 50 q over 171K [beir-repo] | Holes for dense retrievers [beir-paper] |
| CRAG | RAG QA | CRAG | Human + KG templates [crag] | None at chunk level | Human-verified | 4,409 [crag] | No shared corpus ([qa-datasets.md](qa-datasets.md)) |
| RAGChecker set | long-form RAG | RAGChecker | From existing sets | Claims, no gold chunk | **GPT-4-extended** in 6 domains [ragchecker] | 4,162 | Reference answers partly LLM-written |
| MIRAGE | RAG QA | MIRAGE | Human (from NQ, PopQA, TriviaQA, IfQA, DROP) | **LLM (Command-R)**, audited by 3 annotators on 500 chunks: 95% agreement, α 0.85 [mirage-paper] | Human | 7,560 q, 37,800 chunks | Query selection via Llama-3.1-8B |
| RepLiQA | RAG QA | RepLiQA | Human, written from spaCy summaries [repliqa-paper] | Human (`long_answer` copy-pasted, "no check") [repliqa-card] | Human | ~17,955 per split | Proper-noun-heavy questions (§5) |
| AIR-Bench | retrieval | AIR-Bench | **GPT-4** | **LLM + rerankers** | – | 69 datasets (v24.05) [airbench] | No human label check |
| LiveRAG | RAG QA | LiveRAG | **DataMorgana (LLM)** | – | **LLM** | 500 [liverag] | No reported verification |

The recurring core (NQ, HotpotQA, TriviaQA, FEVER, MS MARCO) is human-written, but it is also the training data the roster learned from.

### 5. How viable are synthetic datasets?

#### 5a. Synthetic data for training embedding models (circularity risk)

| Work | Generator | Filter | Reported effect |
|---|---|---|---|
| InPars (Bonifacio et al. 2022) [inpars] | GPT-3 Curie | Keeps the top 10,000 of 100,000 pairs by mean token log-probability | Training on all 100,000 costs 4 MRR@10 points on MS MARCO |
| Promptagator (Dai et al., ICLR 2023) [promptagator] | FLAN 137B, ≤ 8 examples | **Round-trip consistency**: keep (q, d) only if a retriever trained on the generated data ranks d at top-1 ("K to 1") | About +2.5 nDCG@10 on average; it hurt on NFCorpus and SciFact |
| GPL (Wang et al., NAACL 2022) [gpl] | T5 doc2query trained on MS MARCO | Cross-encoder margin pseudo-labels | 45.2 → 51.5 nDCG@10 average on 6 BEIR datasets |
| E5-mistral (Wang et al., ACL 2024) [e5-mistral] | GPT-4 and GPT-3.5-Turbo; 500k examples, 150k instructions, 93 languages | Contamination string-match check | MTEB 66.6 |
| Roster | Qwen3-32B [qwen3emb-report]; Mistral-7B / Mixtral-8x22B [granite-r2]; GPT-5 and others [harrier-blog]; distillation from Qwen3-Embedding-4B [jina-v5-report] | Qwen3: cosine > 0.7 (150M → 12M) | – |

**Why this matters here.**
- Neural retrievers rank LLM-rewritten text above human text with the same relevance labels. ANCE on NQ320K shows Relative Δ = −26.9% at NDCG@1, monoT5 −67.3%, while BM25 leans towards human text ([Dai et al., KDD 2024][dai-2024]).
- An evaluation set whose questions, chunks or answers an LLM wrote may therefore favour embedding models, and especially those trained on that LLM family's outputs (inference).
- Family links on the roster: Qwen3-Embedding learned from Qwen3-32B pairs, and jina-v5 is built on Qwen3 and distilled from Qwen3-Embedding [qwen3emb-report], [jina-v5-report]. The pilot's stand-in generator is a Qwen model ([pilot.md](pilot.md)).

#### 5b. Synthetic evaluation data: the evidence

**The τ ≥ 0.9 convention.** "Pairs of rankings whose Kendall's τ values are at or above 0.9 are often considered 'effectively equivalent'", attributed to Voorhees, SIGIR 2001 ([Yilmaz et al., SIGIR 2008][yilmaz-2008]). Faggioli et al. cite Voorhees for τ = .90 on MAP between two kinds of human judgments [faggioli-2023]. By that bar, Rahmani et al.'s synthetic collections (0.82–0.86) fall just short, and UMBRELA's labels (0.87–0.94) straddle it.

| Study | What was synthetic | How validated | Result |
|---|---|---|---|
| Faggioli et al., ICTIR 2023 [faggioli-2023] | GPT-3.5 relevance labels; TREC-DL 2021, 100 pairs per grade | κ, τ vs human | Binarised κ = 0.26. τ is about 0.6–0.75, read from a figure. They warn of circularity: evaluation "would be overinflated, possibly with perfect performance" |
| Thomas et al., SIGIR 2024 [thomas-2024] | GPT-4 labels (Bing; TREC-Robust04) | κ vs TREC labels | κ 0.20–0.64 by prompt; paraphrases of one prompt gave mean κ 0.50–0.72. Better than crowd workers |
| Rahmani et al., SIGIR 2024 [rahmani-2024] | T5 and GPT-4 queries generated from passages; GPT-4 labels (TREC DL 2023) | System-ranking τ; κ | Experts kept 13 of 48 T5 queries and 18 of 49 GPT-4 queries (32% overall, computed). τ = 0.8151 for synthetic queries with human labels, 0.8568 fully synthetic. κ 0.24 (real queries) and 0.26 (synthetic). "Systems consistently achieve higher performance on synthetic test collections." No clear bias towards GPT-4-based runs |
| UMBRELA, Upadhyay et al. 2024 [umbrela] | GPT-4o labels, DL 2019–2023 | κ; system τ (nDCG@10) | κ 0.31–0.37 (4-grade), 0.42–0.50 (binary). τ 0.87–0.94. Accuracy about 75% on non-relevant but about 30–50% on the relevant grades |
| Upadhyay et al. 2024, TREC RAG [upadhyay-2024] | UMBRELA labels, 301 topics | Run τ vs manual (about 27–30 topics) | τ 0.890–0.944. The authors note there is no human–human comparison |
| Clarke & Dietz 2024/25 [clarke-dietz] | UMBRELA as evaluator **and** as reranker | Planted run plus simulation | Their UMBRELA-reranked run was 5th under automatic and 28th under manual evaluation. τ 0.89 overall, 0.56 among the top 15. With UMBRELA reranking all runs, τ = −0.40 among the top 5 |
| Soboroff, IR Research 2025 [soboroff] | LLM relevance labels in general | Argument | "Whatever we use as the answer key represents both an ideal solution and a ceiling on measurable performance." With LLM labels "you can't measure anything that might perform better than that model". Bottom line: "don't use LLMs to create relevance judgments for TREC-style evaluations" |
| Alaofi et al., SIGIR-AP 2024 [alaofi] | LLM labels under keyword stuffing | Gullibility tests, 9 LLMs | About 26% of random nonsense passages stuffed with query words were labelled "perfectly relevant" (GPT-4, basic prompt). κ does not reveal this |
| Otero et al., SIGIR 2025 [otero-2025] | SynDL GPT-4 qrels, DL 2019–2023 | Agreement of significance decisions | 54–94% of pairs that are non-significant under human qrels become significant under LLM qrels |
| Balog et al., SIGIR 2025 [balog-2025] | LLM judges vs LLM rankers | Experiments | "first empirical evidence of LLM judges exhibiting significant bias towards LLM-based rankers" |
| AIR-Bench, ACL 2025 [airbench] | Everything LLM-generated | Model ranking ρ vs real MS MARCO | ρ = 0.8211 over 17 models (mean 0.8031 over 30 simulated runs) |
| Know Your RAG, COLING 2025 [know-your-rag] | LLM QA generation | 4 annotators, 100 pairs per dataset, Fleiss κ 0.62–0.69 | A simple prompt gives 95% `fact_single`. RAGAS evolutions still give about 60–63% `fact_single` |
| van Elburg et al., SynDAiTE@ECML-PKDD 2025 [van-elburg] | GPT-4o QA, 100 per dataset, no filters | Kendall's τ of RAG configs vs human benchmarks (SQuAD, ASQA, 2 private) | Varying the retriever: τ 0.84 (BLEU) down to 0.08 (context precision). Varying the generator: "low or even negative". Synthetic questions are simpler, with "increased surface-level overlap" with chunks |
| Kucia & Gawlik, CIKM 2026 [kucia-2026] | 1,851 NotebookLM questions vs 322 student queries | Distribution comparison, Hit@5 | 15.7 vs 6.8 words. Hit@5 falls by 0.29–0.37 on real queries. The best synthetic configuration (hybrid) was not best on real queries |
| BES4RAG ([prior-work.md](prior-work.md)) | GPT-4o multiple-choice questions | Pearson between accuracy matrices from automatic and manual questions | 0.78–0.90 |
| DataMorgana (Filice et al., ACL 2025 Industry) [datamorgana]; used by LiveRAG [liverag] | Configurable user and question categories | Diversity against other generators | Claims more "lexically, syntactically, and semantically diverse question sets" (abstract; numbers not read). No check of answer correctness is described |
| RAGAS testset generator [ragas-testgen] | Knowledge-graph-based queries | – | No published validation found |

**For this thesis specifically:**
- **The estimand is wrong for the evidence.** All positive results concern system rankings: Rahmani τ 0.82–0.86, UMBRELA 0.87–0.94, AIR-Bench ρ 0.82. The thesis correlates retrieval metrics with answer quality *per trial*. Item-level agreement in the same studies is κ 0.24–0.50 [rahmani-2024], [umbrela], and per-topic τ is 0.36–0.54 [great-nugget]. Label noise of that size attenuates trial-level correlations (inference, following the attenuation point in [judging.md](judging.md)).
- **Lexical overlap.**
  - When questions are written while looking at the text, BM25 wins. On SQuAD, BM25 beats DPR at top-20 (68.8 vs 63.2), while on NQ DPR wins (78.4 vs 59.1) [dpr].
  - LLM-generated questions show the same surface overlap [van-elburg] and are easier [rahmani-2024], [kucia-2026].
  - RepLiQA's human writers were steered the same way. They worked from spaCy summaries and were told to use "proper nouns and specific details" [repliqa-paper]. This fits the pilot's BM25 Hit@5 of 0.94 against 0.71–0.79 for the embedding models ([pilot.md](pilot.md)), a 0.15-point lead over the best embedding model (computed).
  - spaCy has no built-in abstractive summariser, so the summaries were probably extractive and kept the document's wording (inference; the paper does not say).
- **Easy, single-hop questions** compress the spread of retrieval metrics and answer quality [know-your-rag], [rahmani-2024]. That reduces the variance the correlations need (inference).
- **False-negative gold chunks.** A question generated from one chunk has exactly one labelled gold chunk, and others may answer it too. The problem is documented for MS MARCO [arabzadeh], BEIR [beir-paper] and KILT [kilt].
- **Circularity.** If one family writes the questions, generates and judges, or trained an embedding model, scores inflate. See Faggioli's warning [faggioli-2023], Clarke & Dietz's demonstration [clarke-dietz], Balog et al. [balog-2025], source bias [dai-2024], and self-preference in [judging.md](judging.md).
- **Headroom.** Questions generated from public text may be answerable without context. MIRAGE needed generator-conditioned filtering to remove such queries ([qa-datasets.md](qa-datasets.md)).

## Implications for the map

- **"How is an embedding model validated?"**
  - Cite MTEB(eng, v2) Retrieval (nDCG@10) as each roster entry's external validation [mmteb-paper]. State that no roster paper reports variance or answer quality; that gap is what the thesis fills.
  - Add one cheap external-validity check: the Spearman correlation between the thesis's per-embedding-model Hit@k/NDCG@k and MTEB(eng, v2) Retrieval over the 10 roster embedding models (suggestion). Report it, with n = 10, as descriptive only.
  - Extend the contamination table in [qa-datasets.md](qa-datasets.md) with the "synthetic-data source family" column from §5a.
- **"Which dataset and corpus?"**
  - Keep human-written datasets as primary.
  - For RepLiQA, report BM25's lead and explain it with the documented question-writing instructions [repliqa-paper].
  - Compute a per-query lexical-overlap covariate, for example unigram recall of question tokens in the gold chunk or the BM25 rank of the gold chunk. Report correlations with and without adjusting for it (suggestion).
- **"Synthetic data: use it or not?"** Not as the primary dataset. If used as a secondary set, follow this recipe:
  1. **Writer model.** Choose a family that is none of these: the generator, the judge, or a synthetic-data source or teacher of a roster embedding model. Qwen is ruled out by Qwen3-Embedding and jina-v5, GPT by Harrier, Mistral by Granite R2 [qwen3emb-report], [jina-v5-report], [harrier-blog], [granite-r2] (inference).
  2. **Corpus.** Generate over RepLiQA's human-written fictional corpus. The same corpus then carries human and synthetic questions, which isolates the question source and keeps headroom (suggestion).
  3. **Question types.** Prompt for paraphrase and control the type mix with Know Your RAG's taxonomy [know-your-rag].
  4. **Filtering.** Filter for answerability, not for retrievability:
     - an LLM of a third family must reproduce the reference answer from the gold chunk alone;
     - **do not** use ARES or Promptagator round-trip filtering [ares], [promptagator]. Keeping only queries a retriever ranks first selects for that retriever and truncates the retrieval-metric variance (inference).
  5. **False negatives.** Pool the top-k of all retriever conditions per query and label answer-bearing chunks with an LLM. Audit a sample by hand, as MIRAGE did (100 queries × 5 chunks, 3 annotators) [mirage-paper].
  6. **Human audit.** Check at least 100 queries for answerability, uniqueness and reference-answer correctness. Know Your RAG used 100 per dataset [know-your-rag]; ARES degrades below about 150 [ares]; the CI widths are in [judging.md](judging.md).
  7. **Validate on the thesis's own estimand.** Compare within-query correlations (rmcorr, [statistics.md](statistics.md)) and their bootstrap CIs between the synthetic and the human question sets. System-ranking τ ≥ 0.9 is necessary but not sufficient [yilmaz-2008].
- **What to cite in the method chapter:**
  - embedding-model validation practice: [beir-paper], [mteb-paper], [mmteb-paper];
  - contamination: [mteb-paper], [mteb-maint], [rteb-blog];
  - incomplete labels: [beir-paper], [arabzadeh];
  - lexical overlap: [dpr], [repliqa-paper];
  - synthetic evaluation: [rahmani-2024], [umbrela], [clarke-dietz], [otero-2025], [dai-2024];
  - the τ convention: [yilmaz-2008], citing Voorhees 2001.

## Open questions and surprises

- **Surprise: RepLiQA questions were written from summaries, not from the full document.**
  - Question writers received automatically generated summaries (57–69% of the length, mean 65%) so that some questions would be unanswerable. They were told to name specifics that "uniquely identify the relevant document" [repliqa-paper].
  - This refines the wording in [pilot.md](pilot.md) ("wrote the questions while reading the document").
- **Surprise: MTEB(eng, v2) is "zero-shot" only for some embedding models.** It still contains HotpotQA and FEVER [mteb-benchmarks-py]. Its downsampled retrieval corpora are pools from BM25 and two e5 models [mmteb-paper].
- **Surprise: system-level and item-level agreement diverge sharply.** UMBRELA reaches τ 0.87–0.94 at κ 0.31–0.37 [umbrela]. AutoNuggetizer reaches run τ 0.887 with per-topic τ of 0.36–0.54 [great-nugget].
- **Surprise: three roster embedding models have no validation document beyond a card.** These are all-MiniLM-L12-v2, all-mpnet-base-v2 and Harrier (which also has a blog post). Harrier's English retrieval score is not even complete on MTEB(eng, v2).
- **Open:** does the thesis need a synthetic set at all? The only strong reason would be to test whether BM25's RepLiQA lead is a question-writing artefact. That is answerable with the same-corpus design above.
- **Open:** jina-v5's MMTEB average is 67.7 on the card and 67.0 in report v1. v2 was not checked.

### Not verified from a primary source

- **GTE paper tables.** arXiv HTML 2308.03281 was refused (HTTP 429). The PDF extraction gave gte-small "MTEB average 58.5, retrieval 43.4", which conflicts with the card (61.36 / 49.46). I used the card's numbers.
- **Pages refused or blocked.** Dai et al.'s arXiv HTML and BERGEN's arXiv HTML returned HTTP 429; I read Dai et al.'s arXiv PDF and BERGEN's ACL Anthology PDF instead. Dai et al. on the ACM DL returned 403. OpenReview (MMTEB) showed a browser check; I read arXiv instead. The Semantic Scholar API returned 429.
- **Voorhees, SIGIR 2001** was not read directly; the τ ≥ 0.9 attribution comes from Yilmaz et al. 2008 and Faggioli et al. 2023.
- **Arabzadeh et al.'s journal venue** (Information Retrieval Journal 2022) was not confirmed; the arXiv record lists none.
- **A Granite R2 sentence**, "all tasks being zero-shot except for NQ, Hotpot, FEVER", appeared in a first extraction but could not be re-found verbatim. It is not used above.
- **HotpotQA's question-writing procedure** (whether workers saw paragraphs) beyond the abstract.
- **Figures read through an extraction tool:**
  - Faggioli's τ (from a figure);
  - Thomas et al.'s κ ranges;
  - Alaofi's 26% figure;
  - Know Your RAG's RAGAS percentages (from a figure);
  - BEIR's Hole@10 values;
  - ARES's Table 1 cells.

  Check each against the table or figure before quoting.
- **DataMorgana's validation numbers**: neither the arXiv abstract nor the ACL 2025 Industry abstract gives any; the full text was not read. **RTEB's gap size** (chart only). **Harrier's base model**: its blog does not name it; [embedding-runtime.md](embedding-runtime.md) reads Gemma 3 from its config.
- **Absence claims rest on the pages read**: no variance in roster papers, no RAGAS testset validation, no FlashRAG meta-evaluation.

## Sources

- [airbench] Chen et al., "AIR-Bench: Automated Heterogeneous Information Retrieval Benchmark", ACL 2025. https://aclanthology.org/2025.acl-long.982
- [alaofi] Alaofi, Scholer, Thomas, Sanderson, "LLMs can be Fooled into Labelling a Document as Relevant", SIGIR-AP 2024. https://arxiv.org/abs/2501.17969
- [arabzadeh] Arabzadeh, Vtyurina, Yan, Clarke, "Shallow pooling for sparse labels", arXiv 2109.00062 (2021/2022). https://arxiv.org/abs/2109.00062
- [ares] Saad-Falcon et al., "ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems", NAACL 2024. https://aclanthology.org/2024.naacl-long.20 ; https://arxiv.org/abs/2311.09476
- [balog-2025] Balog, Metzler, Qin, "Rankers, Judges, and Assistants: Towards Understanding the Interplay of LLMs in Information Retrieval Evaluation", SIGIR 2025. https://arxiv.org/abs/2503.19092
- [beir-paper] Thakur et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models", NeurIPS 2021 Datasets & Benchmarks. https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html
- [beir-repo] BEIR repository, dataset table. https://github.com/beir-cellar/beir
- [bergen] Rau et al., "BERGEN: A Benchmarking Library for Retrieval-Augmented Generation", Findings of EMNLP 2024. https://aclanthology.org/2024.findings-emnlp.449
- [bge-card] BAAI/bge-base-en-v1.5 model card. https://huggingface.co/BAAI/bge-base-en-v1.5
- [clarke-dietz] Clarke & Dietz, "LLM-based Relevance Assessment Still Can't Replace Human Relevance Assessment", arXiv 2412.17156 (2024/2025). https://arxiv.org/abs/2412.17156
- [cpack-paper] Xiao et al., "C-Pack: Packed Resources For General Chinese Embeddings", SIGIR 2024. https://arxiv.org/abs/2309.07597
- [crag] Yang et al., "CRAG – Comprehensive RAG Benchmark", NeurIPS 2024 Datasets & Benchmarks. https://proceedings.neurips.cc/paper_files/paper/2024/hash/1435d2d0fca85a84d83ddcb754f58c29-Abstract-Datasets_and_Benchmarks_Track.html
- [dai-2024] Dai et al., "Neural Retrievers are Biased Towards LLM-Generated Content", KDD 2024. https://arxiv.org/abs/2310.20501
- [datamorgana] Filice, Karnin, Horowitz, Lewin-Eytan, Carmel, Maarek, "Generating Diverse Q&A Benchmarks for RAG Evaluation with DataMorgana", arXiv 2501.12789 (2025); published as "Generating Q&A Benchmarks for RAG Evaluation in Enterprise Settings", ACL 2025 Industry Track (https://aclanthology.org/2025.acl-industry.33). https://arxiv.org/abs/2501.12789
- [dpr] Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering", EMNLP 2020. https://aclanthology.org/2020.emnlp-main.550
- [e5-mistral] Wang et al., "Improving Text Embeddings with Large Language Models", ACL 2024. https://aclanthology.org/2024.acl-long.642
- [faggioli-2023] Faggioli et al., "Perspectives on Large Language Models for Relevance Judgment", ICTIR 2023. https://arxiv.org/abs/2304.09161
- [fever] Thorne et al., "FEVER: a Large-scale Dataset for Fact Extraction and VERification", NAACL 2018. https://aclanthology.org/N18-1074
- [flashrag] Jin et al., "FlashRAG: A Modular Toolkit for Efficient Retrieval-Augmented Generation Research", WWW 2025 Resource Track. https://arxiv.org/abs/2405.13576
- [flashrag-hf] FlashRAG datasets card. https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets
- [gpl] Wang, Thakur, Reimers, Gurevych, "GPL: Generative Pseudo Labeling for Unsupervised Domain Adaptation of Dense Retrieval", NAACL 2022. https://aclanthology.org/2022.naacl-main.168
- [granite-card] ibm-granite/granite-embedding-small-english-r2 model card. https://huggingface.co/ibm-granite/granite-embedding-small-english-r2
- [granite-r2] IBM Granite Team, "Granite Embedding R2 Models", arXiv 2508.21085 (2025). https://arxiv.org/abs/2508.21085
- [great-nugget] Pradeep et al., "The Great Nugget Recall: Automating Fact Extraction and RAG Evaluation with Large Language Models", SIGIR 2025. https://arxiv.org/abs/2504.15068
- [gte-card] thenlper/gte-small model card. https://huggingface.co/thenlper/gte-small
- [gte-paper] Li et al., "Towards General Text Embeddings with Multi-stage Contrastive Learning", arXiv 2308.03281 (2023). https://arxiv.org/abs/2308.03281
- [harrier-blog] Huang, Wang, Wei, Lu, Risvik, Li, "Microsoft Open Sources Industry Leading Embedding Model", Bing blog, 2026-04-07. https://blogs.bing.com/search/April-2026/Microsoft-Open-Sources-Industry-Leading-Embedding-Model
- [harrier-card] microsoft/harrier-oss-v1-270m model card. https://huggingface.co/microsoft/harrier-oss-v1-270m
- [hotpotqa] Yang et al., "HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering", EMNLP 2018. https://aclanthology.org/D18-1259
- [inpars] Bonifacio et al., "InPars: Data Augmentation for Information Retrieval using Large Language Models", arXiv 2202.05144 (2022). https://arxiv.org/abs/2202.05144
- [jina-v5-card] jinaai/jina-embeddings-v5-text-small model card. https://huggingface.co/jinaai/jina-embeddings-v5-text-small
- [jina-v5-report] Akram et al., "jina-embeddings-v5-text: Task-Targeted Embedding Distillation", arXiv 2602.15547 (2026). https://arxiv.org/abs/2602.15547
- [kilt] Petroni et al., "KILT: a Benchmark for Knowledge Intensive Language Tasks", NAACL 2021. https://aclanthology.org/2021.naacl-main.200
- [know-your-rag] de Lima et al., "Know Your RAG: Dataset Taxonomy and Generation Strategies for Evaluating RAG Systems", COLING 2025 Industry. https://aclanthology.org/2025.coling-industry.4
- [kucia-2026] Kucia & Gawlik, "Beyond Benchmark Scores: How Synthetic and Authentic Query Distributions Diverge in RAG Evaluation", CIKM 2026. https://arxiv.org/abs/2609.14579
- [liverag] Carmel et al., "SIGIR 2025 – LiveRAG Challenge Report", arXiv 2507.04942. https://arxiv.org/abs/2507.04942
- [minilm-l12-card] sentence-transformers/all-MiniLM-L12-v2 model card. https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2
- [mirage-paper] Park, Moon, Park, Lim, "MIRAGE: A Metric-Intensive Benchmark for Retrieval-Augmented Generation Evaluation", Findings of NAACL 2025. https://arxiv.org/abs/2504.17137
- [mmteb-paper] Enevoldsen et al., "MMTEB: Massive Multilingual Text Embedding Benchmark", ICLR 2025. https://arxiv.org/abs/2502.13595
- [mpnet-card] sentence-transformers/all-mpnet-base-v2 model card. https://huggingface.co/sentence-transformers/all-mpnet-base-v2
- [ms-marco] Bajaj et al., "MS MARCO: A Human Generated MAchine Reading COmprehension Dataset", arXiv 1611.09268. https://arxiv.org/abs/1611.09268
- [mteb-benchmarks-py] MTEB repository, benchmark definitions (`MTEB(eng, v2)`). https://github.com/embeddings-benchmark/mteb/blob/main/mteb/benchmarks/benchmarks/benchmarks.py
- [mteb-maint] Chung et al., "Maintaining MTEB: Towards Long Term Usability and Reproducibility of Embedding Benchmarks", arXiv 2506.21182 (2025). https://arxiv.org/abs/2506.21182
- [mteb-paper] Muennighoff et al., "MTEB: Massive Text Embedding Benchmark", EACL 2023. https://aclanthology.org/2023.eacl-main.148
- [nq] Kwiatkowski et al., "Natural Questions: A Benchmark for Question Answering Research", TACL 2019. https://aclanthology.org/Q19-1026
- [otero-2025] Otero, Parapar, Barreiro, "Limitations of Automatic Relevance Assessments with Large Language Models for Fair and Reliable Retrieval Evaluation", SIGIR 2025. https://arxiv.org/abs/2411.13212
- [promptagator] Dai et al., "Promptagator: Few-shot Dense Retrieval From 8 Examples", ICLR 2023. https://arxiv.org/abs/2209.11755
- [qwen3emb-report] Zhang et al. (Tongyi Lab), "Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models", arXiv 2506.05176 (2025). https://arxiv.org/abs/2506.05176
- [ragas-testgen] RAGAS docs, "Testset Generation for RAG". https://docs.ragas.io/en/stable/concepts/test_data_generation/rag/
- [ragchecker] Ru et al., "RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation", NeurIPS 2024 Datasets & Benchmarks. https://arxiv.org/abs/2408.08067
- [rahmani-2024] Rahmani et al., "Synthetic Test Collections for Retrieval Evaluation", SIGIR 2024. https://arxiv.org/abs/2405.07767
- [repliqa-card] ServiceNow/repliqa dataset card. https://huggingface.co/datasets/ServiceNow/repliqa
- [repliqa-paper] Monteiro et al., "RepLiQA: A Question-Answering Dataset for Benchmarking LLMs on Unseen Reference Content", NeurIPS 2024 Datasets & Benchmarks. https://proceedings.neurips.cc/paper_files/paper/2024/hash/2b23626015b6311369e95a70735cbb72-Abstract-Datasets_and_Benchmarks_Track.html
- [rteb-blog] Liu, Enevoldsen et al., "Introducing RTEB: A New Standard for Retrieval Evaluation", Hugging Face blog, 2025-10-01. https://huggingface.co/blog/rteb
- [sbert-models] Sentence Transformers documentation, "Pretrained Models". https://sbert.net/docs/sentence_transformer/pretrained_models.html
- [soboroff] Soboroff, "Don't Use LLMs to Make Relevance Judgments", Information Retrieval Research 1(1), 2025. https://arxiv.org/abs/2409.15133
- [thomas-2024] Thomas, Spielman, Craswell, Mitra, "Large language models can accurately predict searcher preferences", SIGIR 2024. https://arxiv.org/abs/2309.10621
- [triviaqa] Joshi et al., "TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension", ACL 2017. https://aclanthology.org/P17-1147
- [umbrela] Upadhyay, Pradeep, Thakur, Craswell, Lin, "UMBRELA: UMbrela is the (Open-Source Reproduction of the) Bing RELevance Assessor", arXiv 2406.06519 (2024). https://arxiv.org/abs/2406.06519
- [upadhyay-2024] Upadhyay et al., "A Large-Scale Study of Relevance Assessments with Large Language Models: An Initial Look", arXiv 2411.08275 (2024). https://arxiv.org/abs/2411.08275
- [van-elburg] van Elburg, van der Putten, Marx, "Can we Evaluate RAGs with Synthetic Data?", SynDAiTE workshop at ECML-PKDD 2025. https://arxiv.org/abs/2508.11758
- [yilmaz-2008] Yilmaz, Aslam, Robertson, "A New Rank Correlation Coefficient for Information Retrieval", SIGIR 2008 (attributes τ ≥ 0.9 to Voorhees, "Evaluation by highly relevant documents", SIGIR 2001). https://www.ccs.neu.edu/home/jaa/tmp/RankCorrelation.pdf

[airbench]: https://aclanthology.org/2025.acl-long.982
[alaofi]: https://arxiv.org/abs/2501.17969
[arabzadeh]: https://arxiv.org/abs/2109.00062
[ares]: https://aclanthology.org/2024.naacl-long.20
[balog-2025]: https://arxiv.org/abs/2503.19092
[beir-paper]: https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html
[beir-repo]: https://github.com/beir-cellar/beir
[bergen]: https://aclanthology.org/2024.findings-emnlp.449
[bge-card]: https://huggingface.co/BAAI/bge-base-en-v1.5
[clarke-dietz]: https://arxiv.org/abs/2412.17156
[cpack-paper]: https://arxiv.org/abs/2309.07597
[crag]: https://proceedings.neurips.cc/paper_files/paper/2024/hash/1435d2d0fca85a84d83ddcb754f58c29-Abstract-Datasets_and_Benchmarks_Track.html
[dai-2024]: https://arxiv.org/abs/2310.20501
[datamorgana]: https://arxiv.org/abs/2501.12789
[dpr]: https://aclanthology.org/2020.emnlp-main.550
[e5-mistral]: https://aclanthology.org/2024.acl-long.642
[faggioli-2023]: https://arxiv.org/abs/2304.09161
[fever]: https://aclanthology.org/N18-1074
[flashrag]: https://arxiv.org/abs/2405.13576
[flashrag-hf]: https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets
[gpl]: https://aclanthology.org/2022.naacl-main.168
[granite-card]: https://huggingface.co/ibm-granite/granite-embedding-small-english-r2
[granite-r2]: https://arxiv.org/abs/2508.21085
[great-nugget]: https://arxiv.org/abs/2504.15068
[gte-card]: https://huggingface.co/thenlper/gte-small
[gte-paper]: https://arxiv.org/abs/2308.03281
[harrier-blog]: https://blogs.bing.com/search/April-2026/Microsoft-Open-Sources-Industry-Leading-Embedding-Model
[harrier-card]: https://huggingface.co/microsoft/harrier-oss-v1-270m
[hotpotqa]: https://aclanthology.org/D18-1259
[inpars]: https://arxiv.org/abs/2202.05144
[jina-v5-card]: https://huggingface.co/jinaai/jina-embeddings-v5-text-small
[jina-v5-report]: https://arxiv.org/abs/2602.15547
[kilt]: https://aclanthology.org/2021.naacl-main.200
[know-your-rag]: https://aclanthology.org/2025.coling-industry.4
[kucia-2026]: https://arxiv.org/abs/2609.14579
[liverag]: https://arxiv.org/abs/2507.04942
[minilm-l12-card]: https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2
[mirage-paper]: https://arxiv.org/abs/2504.17137
[mmteb-paper]: https://arxiv.org/abs/2502.13595
[mpnet-card]: https://huggingface.co/sentence-transformers/all-mpnet-base-v2
[ms-marco]: https://arxiv.org/abs/1611.09268
[mteb-benchmarks-py]: https://github.com/embeddings-benchmark/mteb/blob/main/mteb/benchmarks/benchmarks/benchmarks.py
[mteb-maint]: https://arxiv.org/abs/2506.21182
[mteb-paper]: https://aclanthology.org/2023.eacl-main.148
[nq]: https://aclanthology.org/Q19-1026
[otero-2025]: https://arxiv.org/abs/2411.13212
[promptagator]: https://arxiv.org/abs/2209.11755
[qwen3emb-report]: https://arxiv.org/abs/2506.05176
[ragas-testgen]: https://docs.ragas.io/en/stable/concepts/test_data_generation/rag/
[ragchecker]: https://arxiv.org/abs/2408.08067
[rahmani-2024]: https://arxiv.org/abs/2405.07767
[repliqa-card]: https://huggingface.co/datasets/ServiceNow/repliqa
[repliqa-paper]: https://proceedings.neurips.cc/paper_files/paper/2024/hash/2b23626015b6311369e95a70735cbb72-Abstract-Datasets_and_Benchmarks_Track.html
[rteb-blog]: https://huggingface.co/blog/rteb
[sbert-models]: https://sbert.net/docs/sentence_transformer/pretrained_models.html
[soboroff]: https://arxiv.org/abs/2409.15133
[thomas-2024]: https://arxiv.org/abs/2309.10621
[triviaqa]: https://aclanthology.org/P17-1147
[umbrela]: https://arxiv.org/abs/2406.06519
[upadhyay-2024]: https://arxiv.org/abs/2411.08275
[van-elburg]: https://arxiv.org/abs/2508.11758
[yilmaz-2008]: https://www.ccs.neu.edu/home/jaa/tmp/RankCorrelation.pdf
