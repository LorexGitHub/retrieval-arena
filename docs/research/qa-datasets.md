# Which ready-made English QA datasets fit the experiment?

Ticket: [Which ready-made English QA datasets fit the experiment?](https://github.com/LorexGitHub/retrieval-arena/issues/3), part of the map [Map: retrieval-arena v2 thesis harness](https://github.com/LorexGitHub/retrieval-arena/issues/1). Researched 2026-09-26.

## Question

Which ready-made English QA datasets give us queries, reference answers, gold chunks and a shared corpus, with at least several hundred queries? For each candidate: number of queries and corpus size; how gold chunks are annotated; answer format; license; contamination risk for common open-source embedding models; and how likely a 7–8B generator already knows the answers under No-Context (headroom). End with a shortlist of 2–3 for the pilot.

## Answer

- Few ready-made datasets have all four parts (queries, reference answers, gold chunks, one shared corpus) with a corpus this machine can embed about ten times. Most well-known QA sets fail on at least one of three points:
  - no gold passage (PopQA, EntityQuestions);
  - no shared corpus (RAGBench, RGB, CRAG);
  - a corpus in the millions that is also contaminated (BEIR NQ/HotpotQA, BioASQ, TechQA).
- The Wikipedia-QA family (NQ, TriviaQA, SQuAD, HotpotQA) is a poor fit on both axes the old runs exposed:
  - NQ, HotpotQA and MS MARCO are in the fine-tuning data of every embedding model family checked, and TriviaQA or SQuAD appear in most.
  - An 8B generator already knows most TriviaQA answers: 61.00% recall under No-Context vs 70.95% with context.
- **Shortlist for the pilot:**
  1. **RepLiQA**, one late split (`repliqa_3` or `repliqa_4`).
     - Human-written documents about fictional entities, so the generator cannot know the answers: Llama 3 8B Instruct scores 19.43% recall without the document vs 54.82% with it.
     - No embedding model's published training data lists it.
     - CC BY 4.0, one gold paragraph per query, and the smallest corpus (about 3,591 documents per split).
     - Open risk: no retrieval results have been published, so the spread between embedding models is unknown.
  2. **MIRAGE** (nlpai-lab, NAACL 2025 Findings).
     - Built for RAG evaluation: 7,560 queries over one shared pool of 37,800 Wikipedia chunks, with chunk-level support labels.
     - Published whole-pool retrieval scores already show a spread between embedding models (43.25 to 79.40).
     - Closed-book about 7% vs Oracle 83–90% for 7B generators. Apache-2.0.
     - Caveats: (a) queries were filtered using Llama-3.1-8B; (b) Wikipedia text and NQ questions are in the training data of most embedding models (its PopQA slice less so); (c) each query's pool holds only 5 chunks, so Hit Rate@5 may hit a ceiling.
  3. **ClapNQ**, optional contrast.
     - The only manageable ready-made candidate with long-form reference answers (mean 56.8 words), one gold passage per query and a shared 178,891-passage corpus. Apache-2.0.
     - That matters if Faithfulness needs multi-claim answers.
     - Its questions come from NQ, so contamination is high and No-Context quality is probably high. The pilot should drop it early if the measured headroom collapses.

## Findings

Sources are referenced by label and listed at the end. "Computed" marks my arithmetic from reported figures.

### Viable candidates

| Dataset | Queries | Shared corpus | Gold chunk | Reference answer | License | Embedding contamination | Headroom evidence (7–8B generator) |
|---|---|---|---|---|---|---|---|
| **RepLiQA** | 5 splits: 17,955 rows each, last 17,950 [repliqa-size]. 5 questions per document, ~20% `UNANSWERABLE` [repliqa-card] | Pool one split's documents: ≈3,591 docs × ~1,000 words ≈ 3.6M words (computed from [repliqa-card]) | `long_answer`: the paragraph containing the answer, one per question [repliqa-card] | Short, human-written [repliqa-card] | CC BY 4.0 [repliqa-card] | Low: fictional content, named in no training list checked | Large: Llama 3 8B Instruct 19.43% recall without the document, 54.82% with it (repliqa_0, answerable only) [repliqa-paper] |
| **MIRAGE** | 7,560: NQ 3,578, PopQA 3,075, TriviaQA 584, IfQA 248, DROP 75 [mirage-paper] | Yes: 37,800 chunks, 5 per query, 330 BERT tokens, enwiki Sept 2024. Whole-pool retrieval is the paper's setting [mirage-paper] | `doc_pool` labels inside each query's own 5 chunks, mostly 1–2 supporting per query; `oracle` field holds the gold chunk [mirage-paper], [mirage-rows] | Short, with an alias list [mirage-rows] | Apache-2.0 [mirage-hf], [mirage-repo] | Medium–high: Wikipedia text and NQ/TriviaQA questions (see contamination table). PopQA slice lower | Large by construction: Base 6.60% (Llama2-7B) and 7.39% (Qwen2-7B) vs Oracle 82.96% and 90.22% [mirage-paper] |
| **ClapNQ** | 4,946, of which 2,555 answerable: train 1,954, dev 300, test 301 [clapnq-repo] | Yes: 178,891 passages from 4,293 Wikipedia pages, mean 156 words ≈ 27.9M words (computed) [clapnq-paper] | 1 gold passage per question [clapnq-repo] | Long-form, mean 56.8 words, built from non-contiguous sentences of the gold passage [clapnq-paper] | Apache-2.0 [clapnq-repo] | High: NQ questions | Not reported (the paper has no No-Context run [clapnq-paper]). NQ questions target popular facts, so a high No-Context score is likely (inference) |
| MultiHop-RAG | 2,556: inference 816, comparison 856, temporal 583, null 301 [mhrag-paper] | Yes: 609 news articles from 2023-09-26 to 2023-12-26 [mhrag-paper], [mhrag-hf] | Evidence spread over 2–4 articles per query [mhrag-repo] | Yes/no, entity, or before/after [mhrag-paper] | ODC-BY [mhrag-repo] | Low | Reasoning-bound Oracle: accuracy with gold evidence is GPT-4 0.89 but Llama-2-70B 0.32 [mhrag-paper]. Yes/no answers are guessable |
| COVID-QA | 2,019 [covidqa-paper] | Yes: 147 CORD-19 articles, annotated by 15 experts [covidqa-card] | SQuAD-style span with `answer_start`, so a gold chunk can be derived under any chunking [covidqa-card] | Extractive span [covidqa-card] | Apache-2.0 [covidqa-card] | Low–medium: biomedical text is in pre-training (PubMedQA in BGE-M3; PubMed and S2ORC in GTE) | Not reported |
| WiTQA | 14,837 [witqa-repo] | No: retrieval runs over a Wikipedia dump (20211020), so a corpus must be built [witqa-paper], [witqa-repo] | 1 NLI-selected supporting passage, mean 214.3 characters [witqa-paper], [witqa-repo] | Entity set from Wikidata [witqa-paper] | CC BY-SA 4.0 [witqa-repo] | Medium: Wikipedia | Popularity-stratified; larger generators recall popular facts but struggle on rare entity–relation pairs [witqa-paper] |

Shared-corpus retrieval spread that has been published:
- **MIRAGE:** whole-pool scores (Table 2) of 79.40 (nv-embed-v2), 76.65 (E5-Large), 73.73 (BGE-Large) and 43.25 (Contriever). The table also lists E5-Small/Base/Mistral and GTE-Base/Large [mirage-paper].
- **MultiHop-RAG:** Hits@4 of 0.6169 (text-embedding-ada-002), 0.6364 (bge-large-en-v1.5) and 0.6625 (voyage-02), with a reranker [mhrag-paper].
- **ClapNQ:** reports E5-base-v2 as its best dense retriever, run at top-3 [clapnq-paper].
- **RepLiQA:** no retrieval experiment at all [repliqa-paper].

### Contamination: what common embedding models were trained on

"yes" means the source names the dataset. "–" means it is not named, which does not prove absence: GTE also uses the MEDI and BERRI bundles, and Nomic uses parts of MEDI and WikiAnswers [gte-paper], [nomic-paper].

| Embedding model family | MS MARCO | NQ | TriviaQA | SQuAD | HotpotQA | PAQ | Wikipedia text | Source |
|---|---|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | yes | yes | yes | yes (2.0) | – | yes (64.4M pairs) | not checked | [minilm-card] |
| multilingual-E5 | yes | yes | yes | yes | yes | – | yes (pre-training) | [me5-report] |
| BGE-M3 | yes | yes | yes | yes | yes | – | yes (unsupervised) | [bgem3-paper] |
| GTE | yes | yes | yes | – | yes | – | yes (pre-training) | [gte-paper] |
| nomic-embed-text-v1 | yes | yes | – | – | yes | yes (pre-training) | yes (title–body pairs) | [nomic-paper] |
| Qwen3-Embedding | yes | yes | – | – | yes | – | not checked | [qwen3emb-report] |
| bge-*-en-v1.5 | The C-Pack paper only says "200M text pairs" were curated for English and names no sources [cpack-paper] | | | | | | | |

None of these sources names RepLiQA, MIRAGE, ClapNQ, MultiHop-RAG, COVID-QA or PopQA. RepLiQA's content is fictional and was released in stages (repliqa_0 2024-06-12 through repliqa_4 2025-06-09), with the stated aim of preventing leaks into training data [repliqa-card].

### Headroom: what a 7–8B generator knows under No-Context

- **Popular-fact QA collapses headroom.** On TriviaQA, Llama 3 8B Instruct loses only ~10 recall points without context (70.95 → 61.00) and Mistral 7B Instruct ~5 (86.32 → 80.85). The authors say performance "does not significantly drop without context" [repliqa-paper].
- **Fictional content keeps headroom open.** On RepLiQA the same Llama 3 8B Instruct drops from 54.82% to 19.43%, scored on answerable questions only [repliqa-paper].
- **MIRAGE's headroom is engineered.** Its authors "filtered out instances where the model could answer the query without requiring the provided context". They also kept only instances where Llama-3.1-8B answered correctly with context [mirage-paper].
- **Harder web and multi-hop sets have headroom but a low Oracle.** CRAG: at most 34% without RAG, 44% with straightforward RAG [crag-paper]. FRAMES: 0.40 without retrieval, 0.66 with multi-step retrieval [frames-paper].

### Ruled out

| Dataset | Reason | Source |
|---|---|---|
| BEIR NQ | 3,452 queries over 2.68M passages; NQ is in every checked training set | [beir] |
| BEIR HotpotQA / HotpotQA distractor | 7,405 queries over 5.23M passages (BEIR); multi-hop; in 5 of the 6 checked families. The distractor setting gives 10 paragraphs per question; CC BY-SA 4.0 | [beir], [hotpotqa] |
| BEIR FiQA-2018 | 648 queries, 57K corpus, 2.6 relevant docs per query, but no separate reference answer (the relevant posts are the answers) | [beir] |
| BioASQ | 14.91M corpus, not publicly downloadable | [beir] |
| SQuAD, TriviaQA, NQ (raw) | In most training sets; TriviaQA headroom collapses | contamination table, [repliqa-paper] |
| PopQA | 14,267 queries but no passage field, only `s_wiki_title`. Its long-tail questions come with gold chunks through MIRAGE's 3,075 PopQA queries | [popqa-rows], [mirage-paper] |
| EntityQuestions | Templated from T-REx/Wikidata; retrieval over DPR Wikipedia passages, no gold passages; MIT | [entityq] |
| QASPER | 5,049 questions over 1,585 papers, CC BY 4.0. Question writers "read only the title and abstract", so questions refer to one paper and are ambiguous in a shared corpus | [qasper-paper], [qasper-hf] |
| TechQA | 600/310/490 queries over 801,998 technotes; too few queries for the corpus size; data terms not verified | [techqa-paper] |
| CRAG | 4,409 queries behind mock web/KG APIs; no chunk-level gold documented; CC BY-NC 4.0 | [crag-paper], [crag-repo] |
| FRAMES | 824 multi-hop queries; gold at Wikipedia-article level; Apache-2.0 | [frames-hf], [frames-paper] |
| RAGBench | ~98k rows in 12 subsets, but 4 fixed documents per example and no shared corpus; responses generated by gpt-3.5-turbo-1106 | [ragbench-hf] |
| LFRQA (RAG-QA Arena) | Long-form answers with cited gold documents (e.g. Science 1,404, Technology 2,064 queries), but the RobustQA corpus must be rebuilt and its size is not stated | [lfrqa-repo] |
| RGB | Per-question document sets, not a shared corpus; CC BY-NC-SA 4.0 | [rgb-repo] |

## Implications for the map

- **"Pilot: do shortlisted datasets give retrieval spread and headroom?"** Run RepLiQA (one late split), MIRAGE and, optionally, ClapNQ. Specific checks:
  1. No-Context vs Oracle on about 100 queries with the planned generator.
  2. Hit Rate@1..k and MRR spread for about 3 embedding models plus BM25 on the full shared corpus.
  3. MIRAGE: whether Hit Rate@5 saturates, since each query's pool is 5 chunks of one article.
  4. RepLiQA: whether BM25 dominates, because annotators wrote questions while reading the document.
  5. ClapNQ: measure No-Context first and drop it if headroom is small.
- **"Which dataset and corpus does the experiment use?"**
  - Each shortlisted dataset has far more than several hundred answerable queries (RepLiQA ≈14k per split, computed; MIRAGE 7,560), so the run budget, not the dataset, sets the query count.
  - Corpus construction differs:
    - RepLiQA: chunk `document_extracted` and map `long_answer` to a chunk by string matching (the text comes from PDFs, so fuzzy matching may be needed).
    - MIRAGE: ships fixed chunks and labels, so the chunking comes with the dataset.
    - ClapNQ: passages are the chunks.
  - Drop unanswerable queries in all three.
  - Choosing RepLiQA is an **amendment** to the exposé: it trades real-world facts for clean headroom, and it largely removes the named contamination limitation.
- **"Which embedding models form the roster?"**
  - Prefer embedding models whose training data is published: MiniLM, E5, BGE-M3, GTE, Nomic and Qwen3-Embedding all publish it, but bge-en-v1.5's English sources are unpublished.
  - On Wikipedia datasets, NQ, TriviaQA and HotpotQA fine-tuning gives uneven advantages. If MIRAGE is used, report its PopQA slice separately from the NQ/TriviaQA slices.
- **Fog "Contamination check"** now has a concrete form: the embedding model × dataset table above, extended to the final roster.
- **Fog "Relevance beyond the gold chunk":**
  - MIRAGE labels chunks only within each query's own pool.
  - RepLiQA's independent fictional documents make answer-bearing chunks elsewhere unlikely, but this is unverified.
  - ClapNQ labels one passage per question.

## Open questions and surprises

- **Generator-conditioned selection (surprise).** MIRAGE's queries were selected using Llama-3.1-8B: it had to answer correctly with context and fail without. Choosing that generator makes No-Context ≈ 0 by construction. Any generator makes the query sample non-representative. This should become a fog item or a note for whichever ticket picks the generator.
- **RepLiQA leaking into generators.** repliqa_0 has been public since 2024-06-12, so a newer generator may have trained on it. The split used should be released after the generator's training cutoff (repliqa_3: 2025-04-14; repliqa_4: 2025-06-09). This couples the generator choice to the dataset split; I suggest a fog item.
- **Unanswerable queries** make up ~20% of RepLiQA, ~48% of ClapNQ and 301 null queries in MultiHop-RAG. Abstention analysis is out of scope; filter these queries out.
- **Multi-hop datasets are out of scope** (MultiHop-RAG, HotpotQA, FRAMES). The exposé's Oracle is a gold chunk under a fixed k, and multi-hop Oracle quality is limited by reasoning (Llama-2-70B reaches 0.32 even with gold evidence).
- **Name clash.** A medical RAG benchmark is also called "MIRAGE". It was not examined here; everything above refers to nlpai-lab's MIRAGE.
- **Not verified:**
  - whether any embedding model released after mid-2025 trained on RepLiQA or MIRAGE;
  - which NQ/TriviaQA splits MIRAGE drew from;
  - the exact metric definition in MIRAGE's Table 2 (read as top-1 NDCG);
  - ClapNQ's source NQ split;
  - e5-*-v2 (English) and bge-*-en-v1.5 fine-tuning lists;
  - TechQA's distribution terms;
  - LFRQA's corpus size;
  - DomainRAG and the medical MIRAGE (not checked).

## Sources

[repliqa-card]: https://huggingface.co/datasets/ServiceNow/repliqa
[repliqa-size]: https://datasets-server.huggingface.co/size?dataset=ServiceNow/repliqa
[repliqa-paper]: https://arxiv.org/html/2406.11811
[mirage-paper]: https://arxiv.org/html/2504.17137v1
[mirage-repo]: https://github.com/nlpai-lab/MIRAGE
[mirage-hf]: https://huggingface.co/datasets/nlpai-lab/mirage
[mirage-rows]: https://datasets-server.huggingface.co/first-rows?dataset=nlpai-lab/mirage&config=default&split=train
[clapnq-repo]: https://github.com/primeqa/clapnq
[clapnq-paper]: https://arxiv.org/html/2404.02103
[mhrag-repo]: https://github.com/yixuantt/MultiHop-RAG
[mhrag-paper]: https://arxiv.org/html/2401.15391
[mhrag-hf]: https://huggingface.co/datasets/yixuantt/MultiHopRAG
[covidqa-card]: https://huggingface.co/datasets/deepset/covid_qa_deepset
[covidqa-paper]: https://aclanthology.org/2020.nlpcovid19-acl.18/
[witqa-paper]: https://arxiv.org/abs/2402.13492
[witqa-repo]: https://github.com/megagonlabs/witqa
[beir]: https://github.com/beir-cellar/beir
[hotpotqa]: https://hotpotqa.github.io/
[popqa-rows]: https://datasets-server.huggingface.co/first-rows?dataset=akariasai/PopQA&config=default&split=test
[entityq]: https://github.com/princeton-nlp/EntityQuestions
[qasper-paper]: https://arxiv.org/abs/2105.03011
[qasper-hf]: https://huggingface.co/datasets/allenai/qasper
[techqa-paper]: https://arxiv.org/abs/1911.02984
[crag-paper]: https://arxiv.org/abs/2406.04744
[crag-repo]: https://github.com/facebookresearch/CRAG
[frames-paper]: https://arxiv.org/abs/2409.12941
[frames-hf]: https://huggingface.co/datasets/google/frames-benchmark
[ragbench-hf]: https://huggingface.co/datasets/galileo-ai/ragbench
[lfrqa-repo]: https://github.com/awslabs/rag-qa-arena
[rgb-repo]: https://github.com/chen700564/RGB
[minilm-card]: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
[cpack-paper]: https://arxiv.org/abs/2309.07597
[bgem3-paper]: https://arxiv.org/abs/2402.03216
[me5-report]: https://arxiv.org/abs/2402.05672
[gte-paper]: https://arxiv.org/abs/2308.03281
[nomic-paper]: https://arxiv.org/abs/2402.01613
[qwen3emb-report]: https://arxiv.org/abs/2506.05176

- RepLiQA: [dataset card][repliqa-card], [split sizes][repliqa-size], [paper][repliqa-paper]
- MIRAGE: [paper][mirage-paper], [repo][mirage-repo], [HF card][mirage-hf], [rows][mirage-rows]
- ClapNQ: [repo][clapnq-repo], [paper][clapnq-paper]
- MultiHop-RAG: [repo][mhrag-repo], [paper][mhrag-paper], [HF card][mhrag-hf]
- COVID-QA: [HF card][covidqa-card], [paper][covidqa-paper]
- WiTQA: [paper][witqa-paper], [repo][witqa-repo]
- Ruled out: [BEIR][beir], [HotpotQA][hotpotqa], [PopQA rows][popqa-rows], [EntityQuestions][entityq], [QASPER paper][qasper-paper], [QASPER HF][qasper-hf], [TechQA][techqa-paper], [CRAG paper][crag-paper], [CRAG repo][crag-repo], [FRAMES paper][frames-paper], [FRAMES HF][frames-hf], [RAGBench][ragbench-hf], [RAG-QA Arena][lfrqa-repo], [RGB][rgb-repo]
- Embedding model training data: [all-MiniLM-L6-v2][minilm-card], [C-Pack][cpack-paper], [BGE-M3][bgem3-paper], [multilingual-E5][me5-report], [GTE][gte-paper], [Nomic Embed][nomic-paper], [Qwen3-Embedding][qwen3emb-report]
