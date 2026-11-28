# What did prior work find on retrieval metrics vs answer quality?

Ticket: [What did prior work find on retrieval metrics vs answer quality?](https://github.com/LorexGitHub/retrieval-arena/issues/2). Researched 2026-09-26 against the papers themselves (arXiv, CEUR-WS, IEEE Xplore full text) and the authors' code.

## Question

What did the work the exposé cites, and the closest adjacent work, actually do and find about whether retrieval quality predicts answer quality? For each study: dataset and corpus, retrievers and embedding models, generator, retrieval and generation metrics, judge and its validation, unit of analysis and statistics, and headline findings. Then: which design choices should the thesis copy or avoid, and what gap does it fill?

## Answer

- **The exposé's citation block covers three different papers.** arXiv 2507.17442 is *Confident RAG* (math QA), not *From Retrieval to Response*. *From Retrieval to Response* is an IEEE Access 2025 article. "CLiC-it 2025, Beitrag 14" is *BES4RAG*. The literature list needs three separate, corrected entries.
- **No prior study measures what this thesis measures.** Nobody has measured the predictive validity of Hit Rate@k, MRR@k and NDCG@k *per trial*, across several embedding models, placed between No-Context and Oracle, with a human-validated judge. The two query-level correlation studies (eRAG; Tian et al.) compare only two retrievers (BM25 plus Contriever or MonoT5), not a set of embedding models. The two embedding-model studies either analyse means per embedding model with top-1 retrieval and no correlation coefficient (*From Retrieval to Response*), or compute no retrieval metrics at all (*BES4RAG*).
- **Measured per query, retrieval metrics built on gold-chunk labels predict answer quality only weakly.** In eRAG (NQ, BM25), Kendall's tau is 0.18 to 0.22 for MRR, NDCG and Hit Ratio. On HotpotQA it is 0.02 to 0.11. Tian et al. report only a "small positive" Pearson correlation. In both studies the correlation falls as k grows. Hit Ratio's 0.216 on NQ corresponds to about 5% explained variance.
- **Correlations come out larger when difficulty differences between queries are removed.** In a design that compares contexts *within* each query, nDCG, MRR and Hit@5 reach Spearman of roughly 0.5 to 0.74 (UDCG paper). This suggests the thesis should report within-query as well as pooled trial-level correlations.
- **Averaged over queries, better retrieval generally gives better answers, but it depends on the dataset.** The link is strong on SQuAD and weaker on synthesis-heavy Telecom QA (*From Retrieval to Response*). The best embedding model changes per dataset (*BES4RAG*).
- **There is prior evidence of saturation (sub-question 2).** QA correctness begins to plateau at about 5 to 10 retrieved documents and at a retrieval recall of about 0.5. Lowering approximate-search recall@10 to 0.7 costs only 2 to 3% of gold-chunk recall (Leto et al.).
- **Two mechanisms that Hit, MRR and NDCG cannot see explain the weak link.** First, high-ranked non-gold chunks ("distractors") actively hurt: with Llama2-7B, Oracle accuracy falls from 0.564 to 0.363 when 4 distractors are added (Cuconasu et al.). Second, labelling a single gold chunk misses chunks that carry the same answer. Answer-containment labels roughly double eRAG's tau on NQ (about 0.33 to 0.36 against 0.18 to 0.22).
- **Prior work validates its judges thinly.** Where a judge exists, it is validated against another LLM, not against humans (BERGEN: GPT-4; UDCG: Llama-3.3-70B). Exact match fails on No-Context answers (BERGEN). The planned 50 to 100 human annotations would therefore be stronger than anything in this set.

## Findings

### 1. What the exposé's literature list actually points to

- **arXiv 2507.17442** is Chen, Zhao, Chen, *Confident RAG: Enhancing the Performance of LLMs for Mathematics Question Answering through Multi-Embedding and Confidence Scoring* (v1 July 2025, v3 Nov 2025). It is about math QA and does not correlate retrieval metrics with anything. Its only relevance is the claim that RAG gains vary with the choice of a single embedding model. [arXiv abs](https://arxiv.org/abs/2507.17442)
- ***From Retrieval to Response: Tracing the Impact of Embedding Quality in RAG Systems*** is by Amaral Cejas, Guo and Tang (LIST, Luxembourg), IEEE Access 13, pp. 212773–212781, 2025, DOI [10.1109/ACCESS.2025.3644595](https://doi.org/10.1109/ACCESS.2025.3644595). It is open access (CC BY). I found no arXiv version. [LIST portal](https://researchportal.list.lu/publications/detail/from-retrieval-to-response-tracing-the-impact-of-embedding-quality-in-rag-systems), [Semantic Scholar API record](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/ACCESS.2025.3644595?fields=title,abstract,venue,year,openAccessPdf)
- **"CLiC-it 2025, Beitrag 14"** is CEUR-WS Vol-4112, paper 14: Canale, Scotta, Messina (RAI) and Farinetti (Politecnico di Torino), *BES4RAG: A Framework for Embedding Model Selection in Retrieval-Augmented Generation*, published 2025-11-30. In the ACL Anthology the same paper is `2025.clicit-1.15`. [CEUR-WS Vol-4112](https://ceur-ws.org/Vol-4112/), [PDF](https://ceur-ws.org/Vol-4112/14_main_long.pdf), [ACL Anthology PDF](https://aclanthology.org/2025.clicit-1.15.pdf)

### 2. Study by study

**From Retrieval to Response (IEEE Access 2025).** Source for every bullet: [IEEE Xplore full text](https://ieeexplore.ieee.org/document/11300859).
- *Data:* SQuAD, 10,570 QA pairs (the size of the SQuAD v1.1 dev split), plus a private Telecom dataset of 1,000 QA pairs that domain experts extracted from 12 PDFs.
- *Retrieval:* 12 embedding models, 6 general-purpose and 6 for semantic search. Examples: Qwen3-Embedding-0.6B (best on both datasets, about 28% above the worst, msmarco-distilbert-base-tas-b), multilingual-e5-large-instruct, multi-qa-MiniLM-L6-cos-v1 and msmarco-distilbert-dot-v5. Search uses FAISS through LangChain.
- *Retrieval metric:* **top-k is 1.** "Retrieval accuracy" means the retrieved chunk is the one the question was written from, which amounts to Hit@1 with a single gold chunk. The authors state that nDCG, precision and recall are not computed.
- *Generators:* Llama-3.2-3B-Instruct and Qwen2.5-3B-Instruct.
- *Answer quality:* exact match on SQuAD; cosine similarity to the reference answer on Telecom. **No judge.**
- *Analysis:* results are averages over repeated executions per embedding model. A term search of the full text finds no Pearson, Spearman, Kendall, coefficient, p-value or bootstrap. The "strong positive correlation" on SQuAD is a qualitative trend across 12 embedding-model means. There is no Oracle or No-Context condition.
- *Finding:* the correlation is strong on SQuAD but weak on Telecom. The authors explain this with Telecom answers needing synthesis and with Telecom chunks overlapping semantically, so a "wrong" chunk often carries the same information. That is the incomplete-relevance-annotation problem the exposé lists as a limitation.
- *Code:* the [authors' repository](https://github.com/Yuejun-GUO/RAG-exp) is only a generic demo (one EU-directive PDF, Llama-3.2-3B, LangChain FAISS). It does not reproduce the experiment.

**BES4RAG (CLiC-it 2025, paper 14).** Source for every bullet: [CEUR-WS PDF](https://ceur-ws.org/Vol-4112/14_main_long.pdf).
- *Data:* RaiNews (about 16,000 Italian news articles), Medicina33 (about 159 Italian TV transcripts) and Movies (about 2,000 English scripts, metadata and reviews). GPT-4o generated the multiple-choice questions from random text segments. For Movies there is also a manual set of 1,414 questions written by about 80 students.
- *Retrieval:* colbert-xm, text-embedding-3-large (plus a 512-token variant), multilingual-e5-large, all-MiniLM-L6-v2 and stella_en_1.5B_v5. **Passage length is set to each embedding model's maximum token length, so chunking varies with the embedding model.** k takes the values 0, 1, 2, 3, 4, 5 and 10; k = 0 amounts to a No-Context condition.
- *Generators:* Llama-3.1-70B-Instruct and Llama-3.1-8B-Instruct at temperature 0, with a one-token answer.
- *Metrics:* multiple-choice accuracy only. **No retrieval metric is computed**; the authors call gold-source labels impractical. No judge is used.
- *Statistics:* no significance tests; paired tests are listed as future work. The only reported coefficient is the Pearson r between accuracy matrices (embedding model × k) from automatic and manual questions: 0.78 raw, 0.80 row-normalised and 0.90 matrix-normalised.
- *Findings:* the best embedding model differs by dataset. An 8B generator with a strong embedding model beats the 70B generator with a weak one at low k. The 8B generator degrades at high k.

**Cuconasu et al., *The Power of Noise* (SIGIR 2024).** Source for every bullet: [arXiv 2401.14887v4](https://arxiv.org/abs/2401.14887), the camera-ready version; [ACM DL](https://dl.acm.org/doi/10.1145/3626772.3657834).
- *Data:* NQ-open. The corpus is the English Wikipedia dump of 2018-12-20, split into 100-word passages in the DPR style, with NQ's gold chunks added: about 21M passages in total. Other passages that contain the answer are explicitly not counted as gold.
- *Retrieval:* Contriever and BM25, plus ADORE to pick distractors. Search is **exact**, using a FAISS IndexFlatIP index.
- *Generators:* Llama2-7B, Falcon-7B, Phi-2 and MPT-7B.
- *Answer quality:* lenient match, meaning any reference-answer string appears in the output. No judge.
- *Statistics:* condition means with Wilcoxon tests at p < 0.01.
- *Oracle (gold chunk only):* Llama2 0.5642, Phi-2 0.4438, Falcon 0.4330, MPT 0.2148. Adding 1, 2 or 4 ADORE distractors drops Llama2 to 0.4068, 0.3815 and 0.3626.
- *Retrieved contexts* reach far less. Llama2 scores 0.162 to 0.220 with Contriever and 0.201 to 0.249 with BM25 for k from 1 to 10. BM25's top-k answer recall is also higher: 0.2966, 0.4105, 0.5237 and 0.6663 at k = 1, 2, 4 and 10, against Contriever's 0.2502, 0.3569, 0.4784 and 0.6085. So the retrieval metric and answer accuracy rank the two retrievers the same way.
- *Random chunks* added to the context raise accuracy by up to 0.07 (+35%). No No-Context condition is reported (term search of the full text).

**eRAG, Salemi and Zamani (SIGIR 2024).** Source for every bullet: [arXiv 2404.13781](https://arxiv.org/abs/2404.13781), [HTML](https://arxiv.org/html/2404.13781v1).
- *Data:* the KILT validation sets for NQ, TriviaQA, HotpotQA, FEVER and WoW. The corpus is KILT Wikipedia in 100-word passages.
- *Retrieval:* BM25 (Pyserini) and Contriever (Faiss flat index, i.e. exact search).
- *Generator:* a fine-tuned T5-small with Fusion-in-Decoder reading 50 passages; T5-base as a check. **This is far from today's instruction-tuned generators.**
- *Downstream metrics:* exact match, accuracy (FEVER) and F1 (WoW).
- *Relevance labels compared:* KILT provenance (gold-chunk labels), answer containment, Mistral-7B relevance judgments, and eRAG itself, which scores each chunk by the generator's downstream score when given that chunk alone.
- *Unit and statistics:* Kendall's tau and Spearman's rho. For Hit Ratio, tau equals rho (for example 0.216 and 0.216), which happens only when both variables are binary. That implies a **per-query** correlation between binary Hit and binary exact match. This is my inference; the paper does not state the unit.
- *Correlations with downstream exact match, NQ with BM25 (tau/rho):* KILT provenance MRR 0.177/0.205, NDCG 0.179/0.216, Hit Ratio 0.216/0.216. Answer containment MRR 0.361/0.417, Hit Ratio 0.325/0.325.
- *HotpotQA with BM25, KILT provenance:* MRR 0.074, NDCG 0.021, Hit Ratio 0.113.
- *eRAG's gain:* it raises tau by 0.168 to 0.494. **All correlations fall as more passages are retrieved.**

**Tian, Ganguly, Macdonald, *Is Relevance Propagated from Retriever to Generator in RAG?* (ECIR 2025).** Source for every bullet: [arXiv 2502.15025](https://arxiv.org/abs/2502.15025), [HTML](https://arxiv.org/html/2502.15025).
- *Data:* TREC DL 2019 (43 queries) and 2020 (54 queries), with deep human relevance judgments, plus MS MARCO dev-small (6,980 queries). The corpus is MS MARCO passages (8.8M).
- *Conditions:* BM25 and MonoT5, their reversed rankings, and Oracle-like all-relevant and all-non-relevant contexts.
- *Generator:* Llama-3-8B-Instruct, 8-bit, averaged over 5 repetitions.
- *Answer quality:* BERTScore of the answer against the judged-relevant passages. **There are no reference answers.** "Utility" is the relative gain over the 0-shot (No-Context) answer.
- *Unit and statistics:* per-query Pearson r between nDCG@k and utility.
- *Findings:* the correlation is small and positive, and it decreases as k rises from 2 to 15. A better retriever gives better answers on average. I did not extract the exact r values.

**Trappolini, Cuconasu et al., *Redefining Retrieval Evaluation in the Era of LLMs* (UDCG, arXiv Oct 2025).** Source for every bullet: [arXiv 2510.21440](https://arxiv.org/abs/2510.21440), [HTML](https://arxiv.org/html/2510.21440).
- *Data:* PopQA, NoMIRACL-en, KILT-NQ, KILT-TriviaQA and BioASQ.
- *Retrieval:* BGE-large-en-v1.5.
- *Generators:* six, from 3B to 70B (Llama-3.2-3B, Llama-3.1-8B, Llama-3.3-70B, Mistral-7B, Gemma-3-4B, Qwen-2.5-7B).
- *Labels and judge:* Claude 3.7 Sonnet labels passage relevance. That labelling is validated only against Llama-3.3-70B (Cohen's kappa 0.85 on 1,500 passages), not against humans. Gemini 2.0 Flash judges answer correctness.
- *Unit and statistics:* for each query, 10 random 5-passage contexts drawn from the top 25. Spearman correlation between the ranking a metric induces and the ranking by correctness. This is a **within-query** design.
- *Correlations:* nDCG, MRR, MAP and Hit@5 reach about 0.51 to 0.74. eRAG reaches −0.05 to 0.36. UDCG improves on nDCG by up to 36%, with bootstrap p < 0.05.
- *Distractors:* at identical classic-metric scores, strong rather than weak distractors change accuracy by up to 9 percentage points. Position effects turn out marginal in practice.

**Leto et al., *Toward Optimal Search and Retrieval for RAG* (NeurIPS 2024 ATTRIB workshop).** Source for every bullet: [arXiv 2411.07396](https://arxiv.org/abs/2411.07396), [HTML](https://arxiv.org/html/2411.07396).
- *Setup:* ASQA (948 queries), QAMPARI (1,000) and NQ (2,837); retrievers BGE-base and ColBERTv2; generators LLaMA-2-7b-chat and Mistral-7B-Instruct-v0.3; answer metric exact-match recall plus citation metrics.
- *Saturation (verbatim claims):* QA correctness begins to plateau at about 5 to 10 documents, and the difference in average correctness begins to plateau at a retrieval recall of about 0.5.
- *Approximate search:* setting search recall@10 to 0.7 costs only 2 to 3% of gold-chunk recall compared with exact search, and QA performance drops only slightly.
- *No-Context:* Mistral scores 27.3% exact-match recall on ASQA and 46.7% on NQ without context. The high NQ value means a large share of NQ is answerable from the generator's prior knowledge.

**BERGEN, Rau et al. (Naver Labs Europe, 2024).** Source for every bullet: [arXiv 2407.01102](https://arxiv.org/abs/2407.01102), [HTML](https://arxiv.org/html/2407.01102).
- *Retrieval and answers:* across generators, better retrieval (best: SPLADE-v3 with a DeBERTa-v3 reranker) gives better answers.
- *Answer metrics:* exact match fails on zero-shot (No-Context) answers. The authors' SOLAR-10.7B judge ("LLMeval") agrees best with GPT-4 judgments (Kendall's tau), followed by Match and Recall. The validation reference is GPT-4, not humans.
- *Where retrieval helps:* context helps on ASQA, HotpotQA, NQ, TriviaQA and PopQA. It *hurts* on TruthfulQA, ELI5, WoW and SciQ.

### 3. Summary: unit of analysis and effect sizes

| Study | What varies on the retrieval side | Unit of analysis | Statistic | Headline number |
|---|---|---|---|---|
| From Retrieval to Response | 12 embedding models, top-1 | embedding-model means | none (qualitative) | "strong" on SQuAD, weak on Telecom |
| BES4RAG | 5–6 embedding models × k | embedding-model × k means | none for retrieval | best embedding model varies by dataset |
| Cuconasu et al. | Contriever, BM25; context composition | condition means | Wilcoxon | Oracle 0.564 vs retrieved ≤ 0.25 (Llama2-7B) |
| eRAG | BM25, Contriever | per query (inferred) | Kendall, Spearman | tau ≈ 0.18–0.22 NQ; ≈ 0.02–0.11 HotpotQA |
| Tian et al. | BM25, MonoT5 | per query | Pearson | "small positive", falls with k |
| UDCG | contexts from one embedding model | within query | Spearman, bootstrap | ≈ 0.51–0.74 classic metrics |
| Leto et al. | BGE, ColBERTv2, ANN recall | condition means | none reported here | plateau near 5–10 chunks and recall ≈ 0.5 |

### 4. Design choices to copy and to avoid

**Copy:**
- Exact flat search, as Cuconasu et al. and eRAG did; it also matches the exposé.
- 100-word DPR-style passages, with the gold chunks guaranteed to be in the corpus (Cuconasu et al.).
- Query-level Kendall and Spearman correlations (eRAG) or Pearson (Tian et al.).
- Paired per-query tests: Wilcoxon (Cuconasu et al.) or bootstrap (UDCG).
- An Oracle anchor made of gold chunks only (Cuconasu et al.) and a No-Context anchor (Tian et al., Leto et al., BES4RAG's k = 0).
- Several generator sizes only as a robustness note; the thesis holds the generator fixed.

**Avoid:**
- Chunking that varies with the embedding model (BES4RAG). It confounds the one independent variable.
- Top-1 retrieval with only one gold chunk per question (From Retrieval to Response). MRR and NDCG become meaningless and near-duplicate chunks count as misses.
- Analysis on embedding-model means only, with no coefficient or test (From Retrieval to Response, BES4RAG).
- Proxy answers instead of reference answers (Tian et al.).
- Exact match as the only answer metric for verbose generators (BERGEN).
- Judges validated only against another LLM (BERGEN, UDCG).
- Small fine-tuned readers such as T5-small FiD (eRAG), whose results may not transfer.

### 5. The gap this thesis fills

The thesis would be the first to combine four things:
- several open-source embedding models as the *only* varied factor, with chunking, k, generator and prompt fixed and exact search;
- trial-level predictive validity of the standard Hit Rate@k, MRR@k and NDCG@k, reported as correlations with confidence intervals and as explained variance;
- embedding-model differences expressed as headroom share between No-Context and Oracle;
- a judge validated against human annotations.

Tian et al.'s "utility" is the nearest prior normalisation. It measures gain relative to No-Context but is not bounded by Oracle.

## Implications for the map

- **Which dataset and corpus does the experiment use?**
  - *Headroom:* prefer datasets where context demonstrably helps (BERGEN: ASQA, HotpotQA, NQ, TriviaQA, PopQA; not TruthfulQA, ELI5, WoW, SciQ). Check the headroom in a pilot, because a 7B generator already reaches 46.7% on NQ without context (Leto et al.), which shrinks the headroom.
  - *Gold-chunk annotation matters:* a single-gold-chunk design under-credits equivalent chunks (From Retrieval to Response; Cuconasu et al.). Answer-containment labels roughly double eRAG's correlation. Prefer datasets with several or deep relevance labels, or plan a sensitivity analysis with answer-containment labels.
  - *Corpus size under exact search:* a 21M-passage Wikipedia corpus would need about 64.5 GB of float32 vectors per 768-dimensional embedding model (about 86 GB at 1024 dimensions). That exceeds 32 GB of RAM, so the corpus must be bounded or searched exactly in chunks (my arithmetic).
- **How is answer quality scored?**
  - Prior correlation studies used exact match, lenient string match, cosine similarity, BERTScore or multiple-choice accuracy. Only UDCG and BERGEN used a judge.
  - Exact match fails on No-Context answers (BERGEN) and would bias the headroom. Use judge-based Answer Correctness as the primary metric and a lenient match as a cheap cross-check.
  - No reviewed study correlated retrieval metrics with Faithfulness, so that part is new.
- **How is the judge validated?**
  - None of the reviewed judges was validated against humans. BERGEN compared its judge with GPT-4. UDCG compared Claude's relevance labels with Llama-3.3-70B (kappa 0.85). BES4RAG validated only its question generation (r = 0.78 to 0.90).
  - The 50 to 100 human-annotated answers are a contribution of their own. Stratify them by condition so agreement is known separately for No-Context, Oracle and the retriever conditions, since No-Context answers are where string metrics fail.
- **What is the analysis plan?**
  - *Expected effect size:* expect small pooled effects. A Kendall tau of about 0.2 means about 5% explained variance, which is consistent with prior work and not a failure.
  - *Two levels:* report pooled trial-level correlations and within-query ones. UDCG's within-query design gives about 0.5 to 0.74, eRAG's across-query design about 0.2; query difficulty and generator prior knowledge dilute the pooled figure. Query fixed or random effects achieve the within-query view.
  - *Confidence intervals:* resample queries, not trials, because trials are clustered by query.
  - *Coefficients:* Hit@k is binary. Kendall tau-b and Spearman coincide with the phi coefficient against binary correctness, so choose coefficients that handle ties.
  - *k:* the correlation is k-dependent (eRAG, Tian et al.), so report it for the fixed k and state that dependence.
  - *Sub-question 2:* test saturation against Leto et al.'s plateau at recall of about 0.5 and 5 to 10 chunks, for example by binning or segmented regression.

## Open questions and surprises

- **Surprise: the lead citation reports no correlation coefficient.** *From Retrieval to Response* offers motivation and a list of embedding models, but no number to compare against. Its "correlation" is a trend across 12 embedding-model means with top-1 retrieval. The exposé should also fix the three merged entries in its literature list.
- **Candidate ticket: "Which relevance labels do the retrieval metrics use?"** The choice between gold chunk only and gold chunk plus answer-containing chunks changes the measured predictive validity by about 2× (eRAG). It is also how the exposé's "incomplete relevance annotations" limitation becomes testable. It could instead sit inside "Which dataset and corpus does the experiment use?".
- **Candidate fog: which fixed k?** Unless another ticket owns it: the correlation falls with k (eRAG, Tian et al.), correctness plateaus around 5 to 10 chunks (Leto et al.), and small generators degrade at high k (BES4RAG).
- **Candidate fog: corpus size versus exact search on 32 GB of RAM.** This feeds the dataset ticket.
- **Proposed out of scope: utility-aware retrieval metrics (eRAG, UDCG) as extra conditions.** eRAG needs one generator call per retrieved chunk. UDCG needs the generator's logits and LLM relevance labels. They are worth citing in the discussion as the "better metric" line of work, not building. Distractor effects should be named as an explanation for residual variance, not measured separately.
- **Verification status:**
  - *IEEE Access paper:* the per-embedding-model results table and the complete list of 12 embedding models were not extracted; only 5 names were seen in the text.
  - *eRAG:* the per-query unit is inferred from tau being equal to rho, not stated. HTML and PDF extraction agreed on the KILT-provenance cells; I did not rely on the eRAG-row cells, where they disagreed.
  - *Tian et al.:* exact r values were not extracted.
  - *UDCG:* the correlation ranges, the Leto et al. No-Context numbers and the BERGEN details come from rendered HTML read with an extraction tool. Leto's plateau and approximate-search claims were checked verbatim. Treat the rest as close but check them before citing numbers in the thesis.
  - *Cuconasu et al.:* "no No-Context condition" rests on a full-text term search.
