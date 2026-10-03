# Which other papers are similar to this thesis, and are they worth knowing?

Researched 2026-10-03, building on [prior-work.md](prior-work.md). Each paper was checked against its primary source: arXiv HTML, ACL Anthology, ICLR/NeurIPS proceedings, CEUR-WS, or the ECIR 2026 programme. The tool used to read pages extracts and summarises their text, so "verbatim" below means verbatim as that tool reported it. Where I read only the abstract or a summary of a section, the entry says so. Before quoting any number in the thesis, open the PDF and check it.

This note does not repeat papers that are already covered:
- *prior-work.md:* Confident RAG, From Retrieval to Response, BES4RAG, Power of Noise, eRAG, Tian et al. (ECIR 2025), UDCG, Leto et al., BERGEN.
- *judging.md:* RAGAS, ARES, Thakur et al. "Judging the Judges", Adlakha et al., MiniCheck, Zheng et al., Panickssery et al., Haldar & Hockenmaier.
- *comparing-embedding-models.md and qa-datasets.md:* MTEB/MMTEB, RAGChecker, RAGElo, MIRAGE (2504.17137), RepLiQA, and the model reports.
- *evaluation-design.md:* Lost in the Middle (Liu et al., TACL 2024).

## Question

Are there papers similar to this thesis, meaning papers that vary the embedding model or retriever inside a RAG pipeline and measure downstream answer quality, or that test whether retrieval metrics predict answer quality? Are they relevant enough to read and cite?

## Answer

- **Yes, there are similar papers, and the closest ones are recent (2025–2026).** None of them reproduces this thesis's design, though. The thesis varies about 10 small local Sentence-Transformers models as the only factor. It computes Hit/MRR/Precision/NDCG@k and six generation metrics on the same trials. It then asks how much of the answer quality the retrieval metrics explain.
- **Three new papers belong in the "does retrieval predict generation?" line of work** and should be cited:
  - *Samuel et al. (ICTIR 2026):* topic-level Pearson r between retrieval metrics and answer nugget coverage is about 0.19–0.44 on TREC RAG24.
  - *Ghosh et al. (arXiv, Aug 2026):* answer quality on unseen topics could not be predicted from retrieval scores; all 60 leave-one-topic-out regressions had negative cross-validated R².
  - *Tian et al. (ECIR 2026):* single predictors reach Spearman ρ of 0.06–0.30 for answer quality.

  All three agree with prior-work.md that the per-query link is weak. None of them varies a set of small embedding models.
- **One paper complicates the thesis's assumption that a better embedding model gives better answers.** Jin et al. (ICLR 2025) show that stronger retrievers (e5) return *harder* negatives, which hurt the LLM more than BM25's negatives do. Answer accuracy follows an inverted U as k grows. This is a mechanism by which a better Hit/NDCG score need not give a better answer, and the thesis's top-k 3/5/10 sweep can test it.
- **Several applied papers do almost exactly the thesis's design, but less rigorously.** In Arabic (Alsubhi et al. 2025) and Khmer (Ros et al. 2026), they swap embedding models and score with RAGAS-style metrics. They report means, run no correlation analysis, and do not validate the judge. These papers support the claim that the design is useful in practice. They also show that the thesis's contribution has to be its analysis (predictive validity, headroom, saturation), not the comparison itself.
- **Widely cited "best practice" studies pick the embedding model on retrieval metrics alone.** Wang et al. (EMNLP 2024) is an example. That is a citable illustration of the gap the exposé describes.
- **Verdict on novelty:** the claim "no systematic study of several modern embedding models with trial-level predictive validity of Hit/MRR/NDCG for answer quality, anchored between No-Context and Oracle" still holds. It needs to be narrowed:
  - Do not claim to be the first to correlate retrieval with generation. Samuel et al., Ghosh et al., eRAG and Tian et al. already did that.
  - Do not claim to be the first to compare embedding models with downstream metrics. Amaral Cejas et al., BES4RAG, Alsubhi et al. and Ros et al. did that.
  - The novelty is the *combination*: embedding model as the only varied factor, retrieval and answer metrics on the same trials, a correlation analysis, and the No-Context/Oracle anchors.

## Findings

### A. Does retrieval quality predict answer quality? (new, 2024–2026)

**1. Samuel, Martin, Yang, Yates, Lawrie, Soboroff, Dietz, Van Durme. *Beyond Relevance: On the Relationship Between Retrieval and RAG Information Coverage.* ICTIR 2026 (ACM SIGIR ICTIR, Melbourne), pp. 337–348, DOI [10.1145/3805713.3820424](https://doi.org/10.1145/3805713.3820424).** Sources: [arXiv 2603.08819](https://arxiv.org/abs/2603.08819) ([HTML v2](https://arxiv.org/html/2603.08819v2)); venue from [researchr](https://researchr.org/publication/SamuelMYYLSDD26).
- *Setup:* TREC NeuCLIR 2024 (19 topics), TREC RAG 2024 (55 topics) and WikiVideo (57 topics).
- *Retrieval stacks:* 15 text stacks, including BM25, PLAID-X, SPLADE-v3/MILCO, Qwen3-8B-Embed, RRF, and the Qwen3-8B and Rank1-7B rerankers. Each feeds several RAG pipelines, from simple linear ones to iterative LangGraph agents.
- *Metrics:* retrieval is measured with relevance nDCG, α-nDCG, nugget nDCG and subtopic recall. Generation is measured as nugget coverage with Auto-ARGUE and MiRAGE. The analysis uses Pearson r at topic level and at system level.
- *Findings (Samuel et al.):*
  - On RAG24, topic-level Pearson r with nugget coverage is 0.32–0.44 for α-nDCG, 0.29–0.35 for relevance nDCG and 0.19–0.31 for nugget nDCG (Table 3, as extracted).
  - Relevance nDCG correlates "slightly stronger" than α-nDCG on RAG24, because those queries "can often be answered by a single document".
  - Correlation is stronger when the retrieval and generation objectives match: α-nDCG r = 0.81 on matched versus 0.35 on mismatched tasks.
  - Iterative agentic pipelines decouple retrieval quality from answer quality.
  - Qwen3-8B-Embed reaches α-nDCG 0.683 against BM25's 0.450 on RAG24.
- **Verdict: Must cite.** It is the most recent peer-reviewed study of exactly the main question (HF). Its topic-level r of about 0.3–0.4 gives the thesis an external benchmark for effect size. It differs from the thesis in three ways: it uses report-style nugget coverage rather than short-answer correctness, its retrieval stacks are large and heterogeneous rather than small embedding models, and it has no Hit Rate/MRR and no faithfulness. Its "linear pipelines keep the correlation" finding supports the thesis's fixed, single-shot pipeline.

**2. Ghosh, Mukhopadhyay, Chatterjee. *Assessing the Downstream Utility of Evidence-Aware Retrieval in RAG.* arXiv 2608.26379 (Aug 2026), preprint; I could not find a venue.** Source: [arXiv HTML](https://arxiv.org/html/2608.26379).
- *Setup:* first-stage retrievers BM25, SPLADE-v3, BGE, Contriever, TCT-ColBERT and TAS-B, plus cross-encoder and bi-encoder rerankers (MiniLM-L6/L12, BGE, E5, GTE).
- *Data:* TREC-COVID, NFCorpus, SciFact, TREC-DL 19/20 and TREC RAG 2025.
- *Generation and judging:* Gemma3-27B generates; nugget-based answer scores are judged by Qwen3-30B, with Claude as a sensitivity judge.
- *Findings (Ghosh et al.):*
  - Retriever rankings under relevance and under "answer-support" labels agree only partly (Kendall τ_b 0.378–0.746).
  - "All 60 leave-one-topic-out OLS models have negative cross-validated R²". Neither ordinary nor evidence-aware retrieval scores predicted answer quality on unseen topics.
  - Whether filtering helps depends on the judge: Qwen +0.029 (p = 0.03), Claude −0.0003 (p = 0.98).
- **Verdict: Must cite (as a preprint).** It is the strongest recent negative result on predictive validity, and its judge-dependence finding supports the thesis's plan to validate the judge with humans. The two designs differ in scope: Ghosh et al. predict *out of sample, across topics*, while the thesis estimates *in-sample, trial-level* association. The thesis should say which of the two it claims.

**3. Tian, Ganguly, Macdonald. *Predicting Retrieval Utility and Answer Quality in Retrieval-Augmented Generation.* ECIR 2026, full paper.** Sources: [arXiv 2601.14546](https://arxiv.org/abs/2601.14546) ([HTML](https://arxiv.org/html/2601.14546v1)); acceptance confirmed on the [ECIR 2026 programme](https://ecir2026.dryfta.com/programme/abstract-archive/abstract/public/42/predicting-retrieval-utility-and-answer-quality-in-retrieval-augmented-generation). This is the same group's follow-up to the Tian et al. ECIR 2025 paper in prior-work.md.
- *Setup:* NQ (3,610 test queries), Llama-3-8B-Instruct, the retrievers BM25, BM25≫MonoT5 and E5, and k ∈ {2, 3, 5, 7, 10}. Linear regression combines query-performance-prediction (QPP) features, reader perplexity of the context, and readability features.
- *Findings (Tian et al. 2026):*
  - Single QPP predictors reach Spearman ρ 0.06–0.30 for answer quality.
  - The best ensemble reaches ρ ≈ 0.40 (E5, k = 2).
  - Context perplexity under the generator adds signal across all retrievers.
  - Pre-generation prediction gets worse as k grows.
- **Verdict: Useful context, and cite it next to Tian et al. 2025.** It confirms that retrieval-side signals explain only a small share of answer variance, and it adds a reader-side predictor (perplexity) that the thesis could mention as future work. Its "utility" is gain over No-Context, which is close to the thesis's headroom idea.

**4. Alinejad, Kumar, Vahdat (Thomson Reuters Labs). *Evaluating the Retrieval Component in LLM-Based Question Answering Systems.* arXiv 2406.06458 (June 2024), preprint.** Source: [arXiv HTML](https://arxiv.org/html/2406.06458v1). The arXiv page lists no venue.
- *Setup:* NQ-open (2,889 questions) over 21M Wikipedia chunks, e5-large-v2 with k ∈ {1, 5, 10}, GPT-4 and ChatGPT as generators.
- *Metrics:* conventional Precision/Recall/F1@k compared with "LLM-retEval", in which an LLM judges whether the retrieved chunks support the gold answer.
- *Findings (Alinejad et al.):*
  - Conventional metrics penalise retrievers for unannotated correct chunks and miss distractors.
  - After removing failure cases, LLM-retEval and end-to-end QA reach Spearman 0.87@1, 0.80@5 and 0.73@10. The correlation again falls with k.
- **Verdict: Useful context.** It is a third source, after eRAG and UDCG, showing that gold-chunk labels understate the link. This supports the "which relevance labels?" sensitivity analysis proposed in prior-work.md.

### B. Mechanisms that break "better embedding model, better answer"

**5. Jin, Yoon, Han, Arık. *Long-Context LLMs Meet RAG: Overcoming Challenges for Long Inputs in RAG.* ICLR 2025.** Sources: [ICLR proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/5df5b1f121c915d8bdd00db6aac20827-Paper-Conference.pdf), [arXiv 2410.05983](https://arxiv.org/html/2410.05983).
- *Setup:* retrievers e5, BM25, Contriever and BGE; generators Gemma-7B, Gemma-2-9B, Mistral-Nemo-12B and Gemini-1.5-Pro; the number of retrieved passages is varied.
- *Findings, verbatim from the proceedings PDF:*
  - "increasing the number of retrieved passages initially improves performance, but then leads to a sharp decline or plateau."
  - "The strength of the retriever directly correlates with the difficulty of the retrieved hard negatives. LLMs struggle more with hard negatives from stronger retrievers (e.g., e5) compared to those from weaker retrievers (e.g., BM25)."
  - Per the arXiv HTML, as extracted: e5's higher retrieval precision did not protect it from steeper degradation.
- **Verdict: Must cite.** It is the clearest peer-reviewed mechanism by which the thesis's ranking metrics can over-predict answer quality for strong embedding models, especially at k = 10. It is a testable hypothesis for the thesis: is the gap between retrieval rank and answer rank larger for the strongest models (bge-large, qwen3-embedding) at k = 10 than at k = 3? It extends the distractor finding of Cuconasu et al. (prior-work.md) from injected distractors to distractors the retriever itself produces.

**6. Joren, Zhang, Ferng, Juan, Taly, Rashtchian. *Sufficient Context: A New Lens on Retrieval Augmented Generation Systems.* ICLR 2025.** Sources: [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/33dffa2e3d2ab74a783d1a8c292f66d9-Abstract-Conference.html), [arXiv 2411.06037](https://ar5iv.labs.arxiv.org/html/2411.06037).
- *Setup:* FreshQA, Musique and HotpotQA with Gemini 1.5 Pro, GPT-4o, Claude 3.5 Sonnet, Gemma 2 27B and Mistral 7B. A Gemini autorater labels whether the context is "sufficient"; it reaches 93% accuracy on 115 human-labelled examples.
- *Findings (Joren et al.):*
  - Models answer correctly in 35–62% of cases where the context is *insufficient*, through parametric knowledge and other routes.
  - Smaller models "hallucinate or abstain often, even with sufficient context" (abstract).
  - Adding context lowers abstention, for example Claude 3.5 from 84.1% to 52%.
- **Verdict: Useful context.** It explains two sources of residual variance the thesis will see: correct answers on retrieval misses (parametric knowledge, which the No-Context anchor measures) and wrong answers on hits (generator failure, which the Oracle anchor measures). It is a good citation for why both anchors are needed.

### C. Embedding models or retrievers compared inside RAG with downstream metrics

**7. Xiong, Jin, Lu, Zhang. *Benchmarking Retrieval-Augmented Generation for Medicine* (MIRAGE/MedRAG).** Findings of ACL 2024, pp. 6233–6251, DOI [10.18653/v1/2024.findings-acl.372](https://doi.org/10.18653/v1/2024.findings-acl.372). Sources: [ACL Anthology](https://aclanthology.org/2024.findings-acl.372/), [arXiv HTML](https://arxiv.org/html/2402.13178). This is a different MIRAGE from the 2504.17137 benchmark in qa-datasets.md.
- *Setup:* 7,663 medical multiple-choice questions from 5 datasets; retrievers BM25, Contriever, SPECTER, MedCPT and RRF fusions; 5 corpora; 6 LLMs; 41 combinations in total.
- *Findings (Xiong et al.):*
  - MedCPT (a domain retriever) "constantly outperforms other candidates".
  - RRF fusion helps.
  - Accuracy grows roughly log-linearly with the number of snippets, with diminishing returns.
  - Accuracy shows a U-shape over the gold snippet's position (lost-in-the-middle).
- **Verdict: Useful context.** It is the canonical large peer-reviewed benchmark that varies the retriever and reports end-to-end accuracy. It reports no retrieval metrics and no correlation, so it supports the thesis's gap statement. Its log-linear k finding is a reference for the k sweep.

**8. Wang et al. (Fudan). *Searching for Best Practices in Retrieval-Augmented Generation.* EMNLP 2024 (main).** Source: [ACL Anthology](https://aclanthology.org/2024.emnlp-main.981/) ([PDF](https://aclanthology.org/2024.emnlp-main.981.pdf)).
- *Setup:* a module-by-module RAG ablation covering chunking, embedding, vector DB, query classification, reranking, repacking and summarisation.
- *Embedding comparison (Table 5):* LLM-Embedder, bge-small/base/large, gte, e5 and all-mpnet-base-v2 are compared on MS MARCO with MRR@1/10/100 and R@1/10/100 only.
- *Findings (Wang et al.):* LLM-Embedder was chosen because it "achieves comparable results with BAAI/bge-large-en, however, the size of the former is three times smaller". The embedding choice was **not** evaluated on answer quality. Chunk sizes from 128 to 2048 tokens were compared on faithfulness and relevancy (512 tokens: 97.59 / 97.41).
- **Verdict: Must cite (as motivation).** A highly cited "best practices" paper that picks the embedding model on retrieval metrics alone, with several of the thesis's own models (bge, gte, mpnet). It is direct evidence for the exposé's claim that embedding choice is usually made without measuring downstream effect.

**9. Caspari, Ghosh Dastidar, Zerhoudi, Mitrović, Granitzer (Univ. Passau). *Beyond Benchmarks: Evaluating Embedding Model Similarity for Retrieval Augmented Generation Systems.* IR-RAG 2024 workshop @ SIGIR 2024, CEUR-WS Vol-3784, short4, pp. 62–70.** Sources: [CEUR-WS Vol-3784](https://ceur-ws.org/Vol-3784/) ([PDF](https://ceur-ws.org/Vol-3784/short4.pdf)), [arXiv HTML](https://arxiv.org/html/2407.08275v1).
- *Setup:* 19 embedding models (e5, t5, bge, gte families, OpenAI, Cohere, SFR-Mistral, mxbai, UAE) on 5 BEIR datasets. Similarity is measured with CKA on embeddings and Jaccard/rank similarity on the top-k results. There is no generation step.
- *Findings (Caspari et al.):*
  - Even the most similar models rarely exceed Jaccard 0.6 at top-10. Jaccard falls to 0.18 on larger corpora.
  - Similarity "vary most for small k", the very k values used in practice.
  - bge-large, UAE and mxbai have almost identical embeddings.
- **Verdict: Useful context.** It shows that models with similar benchmark scores still retrieve different chunks. That variation is why trial-level analysis across embedding models has signal. It also warns that near-duplicate models such as the bge family in the thesis add less independent variation than their count suggests.

**10. Alsubhi et al. *Optimizing RAG Pipelines for Arabic: A Systematic Analysis of Core Components.* arXiv 2506.06339 (June 2025), preprint.** Source: [arXiv HTML](https://arxiv.org/html/2506.06339v1).
- *Setup:* 6 Arabic datasets, 4 chunking strategies and 6 embedding models (bge-m3, multilingual-e5-large, snowflake-arctic-embed-l-v2, gte-multilingual-base and two Arabic-specific models). The study adds the bge-reranker-v2-m3 reranker and compares two generators (Aya-8B, StableLM-1.6B).
- *Metrics:* RAGAS context precision/recall, faithfulness and answer relevancy, combined into one score. There are no rank metrics (no NDCG/MRR).
- *Findings (Alsubhi et al.):* bge-m3 scores highest (70.99), just ahead of multilingual-e5-large (70.31). Multilingual models beat the Arabic-specific ones. The reranker raises the score from 70.99 to 74.15.
- **Verdict: Useful context.** It has the same "swap the embedding model, score with RAGAS" design. Its weaknesses show what the thesis does better: no rank-based retrieval metrics, a blended score, no correlation analysis and no judge validation.

**11. Ros, Pov, Chhor, Ly, Cho, Khoeurn. *A Comparative Study of Language Models for Khmer Retrieval-Augmented Question Answering.* arXiv 2605.22099 (May 2026), preprint.** Source: [arXiv HTML](https://arxiv.org/html/2605.22099).
- *Setup:* 200 Khmer telecom QA pairs over about 7,000 chunks. Retrievers are BGE-M3, Jina-Embeddings-v3 and Qwen3-Embedding (≈0.6B). Five 7–9B generators are compared.
- *Metrics:* **Hit Rate@k, MRR@k, Precision@k** plus six RAGAS-style metrics (faithfulness, answer relevance, context relevance, factual correctness, answer similarity, answer correctness).
- *Findings (Ros et al.):*
  - BGE-M3 Hit@3 = 0.285 against Qwen3-Embedding 0.175 and Jina v3 0.135.
  - Jina v3 showed the highest cosine similarity yet the poorest accuracy.
  - Retrieval was "a significant bottleneck".
  - The authors judge verdict-based metrics (faithfulness, factual correctness) more reliable than similarity-based ones.
- **Verdict: Useful context.** It has the closest *metric set* to the thesis (Hit/MRR/Precision + faithfulness/answer relevancy) and includes Qwen3-Embedding. However, the generator comparison uses the one best retriever, so it does not trace embedding differences into answers. It also has small n and no correlation. It is also a counterpoint to Amaral Cejas et al., where Qwen3-Embedding-0.6B was best: model rankings do not transfer across languages and domains.

**12. Strich, Semmann, Biemann (Univ. Hamburg). *EncouRAGe: Evaluating RAG Local, Reliable, and Efficient.* RAG4Reports 2026 workshop, pp. 36–46.** Sources: [ACL Anthology](https://aclanthology.org/2026.rag4reports-1.5/), [arXiv 2511.04696](https://arxiv.org/html/2511.04696v1). The arXiv v1 title is "…Local, Fast, and Reliable" and also lists Scharfenberg as an author.
- *Setup:* a local toolkit on vLLM; HotpotQA, FeTaQA, FinQA and BioASQ (about 25k QA pairs); multilingual-e5-large-instruct; Gemma3-27B; BM25, hybrid and reranker variants; retrieval metrics (MRR, MAP, nDCG, Recall@k) alongside generation and LLM-judge metrics.
- *Findings (Strich et al., as extracted from arXiv v1):*
  - Hybrid BM25 is best on all four datasets.
  - Reranking gave "consistent performance gains in the retriever metrics" but "only meaningful gains in HotPotQA and FinQA" on answers.
  - Gains saturate at a reranking ratio of 3.
  - Standard RAG stays below the Oracle.
- **Verdict: Useful context.** It is the closest *system* to retrieval-arena: local, computing both metric families on the same runs, from a German group. Its observation that retrieval gains do not always reach the answers is anecdotal support for the main question. It does not vary embedding models, so there is no overlap in findings.

**13. Thakur, Lin, Havens, Carbin, Khattab, Drozdov. *FreshStack: Building Realistic Benchmarks for Evaluating Retrieval on Technical Documents.* NeurIPS 2025, Datasets & Benchmarks Track, DOI 10.52202/085713-5255.** Sources: [NeurIPS proceedings](https://papers.nips.cc/paper_files/paper/2025/hash/e6b5bcc872666d37c469e5c5ba723669-Abstract-Datasets_and_Benchmarks_Track.html), [arXiv 2504.13128](https://arxiv.org/html/2504.13128).
- *Setup:* 5 technical-domain datasets with nugget-level labels. Retrievers are BM25, BGE-Gemma-2, E5-Mistral, Voyage-large-2 and fusion, measured with α-nDCG@10, Coverage@20 and Recall@50. A RAG experiment uses the "All Strict" nugget score.
- *Findings (Thakur et al., from the abstract and §6.2 as extracted):*
  - Retrievers "drastically underperform oracle systems".
  - Fusion beats every single model.
  - Rerankers help on only 3 of 5 topics.
  - "Retrieved context is key for RAG accuracy".
  - I found no reported correlation between retrieval and RAG scores.
- **Verdict: Useful context.** It supports the Oracle-headroom framing (TF1) and the claim that leaderboard-strong models leave large headroom on fresh, uncontaminated data. This parallels the thesis's RepLiQA rationale.

### D. Chunking × embedding

**14. Qu, Tu, Bao. *Is Semantic Chunking Worth the Computational Cost?* Findings of NAACL 2025, pp. 2155–2177.** Sources: [ACL Anthology](https://aclanthology.org/2025.findings-naacl.114/), [arXiv HTML](https://arxiv.org/html/2410.13070v1).
- *Setup:* fixed-size versus semantic chunkers; three embedding models from different MTEB tiers; document retrieval, evidence retrieval and answer generation (BERTScore) on BEIR and RAGBench data.
- *Findings (Qu et al.):*
  - The answer-generation differences between chunkers are "minimal".
  - Chunker performance "largely depends on how effectively the embedding models capture the semantic richness of individual sentences, rather than the chunking strategy itself."
- **Verdict: Useful context.** It justifies holding chunking fixed: it is a second-order factor next to the embedding model. This supports the thesis's design choice and complements prior-work.md's warning about BES4RAG's chunking that varies with the model.

**15. Bhat, Rudat, Spiekermann, Flores-Herr (Fraunhofer IAIS). *Rethinking Chunk Size for Long-Document Retrieval: A Multi-Dataset Analysis.* arXiv 2505.21700 (v2, July 2025), preprint.** Source: [arXiv HTML](https://arxiv.org/html/2505.21700v2).
- *Setup:* chunk sizes 64–1024 tokens; Stella (decoder-based) versus Snowflake Arctic Embed L v2 (encoder-based); six QA datasets; Recall@1–5 only.
- *Findings (Bhat et al.):* Stella is stronger at 512–1024 tokens, while Snowflake is competitive on small chunks. The best chunk size interacts with the embedding model. The authors state that they do not evaluate generation.
- **Verdict: Useful context (one sentence in the limitations).** A fixed chunk size can favour some of the thesis's models over others, for example decoder-based Qwen3/harrier against encoder-based MiniLM/bge. Name this as a threat to validity.

### E. Evaluation methodology (not already in judging.md)

**16. Roychowdhury, Soman, Ranjani, Gunda, Chhabra, Bala (Ericsson). *Evaluation of RAG Metrics for Question Answering in the Telecom Domain.* ICML 2024 Workshop on Foundation Models in the Wild.** Source: [arXiv HTML 2407.12873](https://arxiv.org/html/2407.12873v1).
- *Setup:* six RAGAS metrics (faithfulness, answer relevance, context relevance, answer similarity, factual correctness, answer correctness) compared with subject-matter-expert judgments on telecom QA. Embedding variants are compared, including domain-adapted ones.
- *Findings (Roychowdhury et al.):*
  - Factual correctness and faithfulness "are good indicators of correctness of the RAG response with respect to expert evaluation".
  - Answer relevance, context relevance and answer similarity "are relatively unreliable for interpretation", because they depend on cosine similarity and context length.
  - Metric values for correct retrieval are ≥ those for incorrect retrieval (p < 0.05).
- **Verdict: Must cite (in the metrics chapter).** It is one of the few human-expert validations of the exact RAGAS metrics the thesis uses. It predicts that the thesis's *answer relevancy* and *semantic similarity* will be the weakest generation metrics. That is a concrete hypothesis for the "which metric correlates best" part of the exposé.

### Checked and skipped

- **Finardi et al., *The Chronicles of RAG: The Retriever, the Chunk and the Generator*, arXiv 2401.07883 (Jan 2024, preprint).** [arXiv HTML](https://arxiv.org/html/2401.07883v1). Setup: one Portuguese book, 140 GPT-4-generated questions, ADA-002/BM25/hybrid/reranker. Findings: MRR@10 goes from 0.565 to 0.919, and 3 chunks beat 9. **Skip, or at most a footnote:** n = 140, one document, a proprietary embedding model.
- **Wu, Zeng, Ding, *Fact or Facsimile? Evaluating the Factual Robustness of Modern Retrievers*, CIKM '25.** [arXiv HTML 2508.20408](https://arxiv.org/html/2508.20408v1). Setup: 12 MTEB-leading embedding checkpoints. Finding: accuracy falls to 25–35% on factual distractors, against 60–70% for their base LLMs. **Skip:** not a RAG pipeline. It could support the distractor argument in one sentence.
- **Akarsu, Karaman, Mierbach, *From BM25 to Corrective RAG: Benchmarking Retrieval Strategies for Text-and-Table Documents*, arXiv 2604.01733 (Apr 2026).** [arXiv](https://arxiv.org/abs/2604.01733), abstract only. Setup: financial text-and-table QA. Finding: BM25 beats dense retrieval. **Skip:** a different domain, read from the abstract only.
- **Reuter et al., *Towards Reliable Retrieval in RAG Systems for Large Legal Datasets*, NLLP 2025.** [ACL Anthology PDF](https://aclanthology.org/2025.nllp-1.3.pdf). **Skip:** retrieval only; the authors state that they did not measure generation.
- **Dallaire, *Practical RAG Evaluation: A Rarity-Aware Set-Based Metric…*, arXiv 2511.09545.** **Skip:** single author, proposes a new set metric, no validation of its link to answer quality.

## Read these first

1. **Samuel et al., ICTIR 2026.** The most recent peer-reviewed answer to the main question, with Pearson r ≈ 0.2–0.44 at topic level, which is an effect-size benchmark.
2. **Jin et al., ICLR 2025.** Stronger retrievers produce harder distractors, and accuracy follows an inverted U over k. This is the main mechanism that could make Hit/NDCG over-predict answer quality for the best models, and it is testable with the thesis's k = 3/5/10.
3. **Ghosh et al., arXiv 2608.26379.** Retrieval scores fail to predict answers on held-out topics (negative R²), and the effect depends on the judge. It is the sharpest recent counter-evidence and supports the human-validated judge.
4. **Roychowdhury et al., ICML-W 2024.** An expert validation of exactly the RAGAS metrics the thesis uses; it predicts which generation metrics will be weakest.
5. **Wang et al., EMNLP 2024.** The citable example of choosing the embedding model on MRR/Recall alone, which motivates the thesis.

## What this means for the novelty claim

- **Overlap is real but partial.** Embedding-model × downstream comparisons exist: Amaral Cejas et al., BES4RAG, Alsubhi et al., Ros et al. and Xiong et al. Correlation studies of retrieval against generation also exist: eRAG, Tian et al. 2025/2026, UDCG, Alinejad et al., Samuel et al. and Ghosh et al. No paper I found joins the two strands. None takes a set of ~10 small open embedding models as the *only* varied factor and computes trial-level correlations of Hit/MRR/Precision/NDCG@k with several answer metrics, faithfulness among them, between No-Context and Oracle anchors, with a judge validated by humans.
- **Suggested wording:** "Prior work either compares embedding models by mean downstream scores without relating them to retrieval metrics (Amaral Cejas et al. 2025; Canale et al. 2025; Alsubhi et al. 2025; Ros et al. 2026), or correlates retrieval metrics with answer quality using few, heterogeneous retrievers (Salemi & Zamani 2024; Tian et al. 2025; Samuel et al. 2026; Ghosh et al. 2026). This thesis combines both…" Avoid "first study to measure the effect of embedding models on answers".
- **Expected-result framing.** Four sources now point to a weak-to-moderate link: eRAG, Tian et al. 2025/2026, Samuel et al. and Ghosh et al. A pooled per-trial r of about 0.2–0.4 would be *consistent* with this literature, not a failure.
- **New hypotheses the literature hands the thesis:**
  - (a) The gap between retrieval and answer widens for stronger models at larger k (Jin et al.).
  - (b) Answer relevancy and semantic similarity correlate least with human judgment (Roychowdhury et al.).
  - (c) Near-duplicate models (the bge sizes) contribute little independent variance (Caspari et al.).

## Open questions

- **Ghosh et al. (2608.26379) is two months old and has no venue.** Recheck its status before submission. Its "five benchmarks" plus TREC RAG 2025 count should be checked against the PDF.
- **Samuel et al.'s Table 3 ranges** are as extracted by the tool. Check the exact r values and the system-level numbers in the ACM version before quoting them.
- **Jin et al.:** I verified the quoted sentences in the proceedings PDF. The "precision versus accuracy paradox" detail comes from the arXiv HTML summary; check the figure before citing specific numbers.
- **Alinejad et al.:** the page shows an ACM template but no confirmed venue. Cite it as an arXiv preprint.
- **EncouRAGe:** the findings were read from arXiv v1. The workshop version has a changed title and author list, so check that the "only meaningful gains in HotPotQA and FinQA" sentence survives in the RAG4Reports version.
- **Not yet searched in depth:** German-language RAG embedding comparisons (relevant if the thesis discusses multilinguality), and the TREC RAG 2024/2025 overview papers. The latter contain large retrieval-run × generation-score datasets that could serve as an external replication source.
