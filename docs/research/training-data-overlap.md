# Training-data overlap: have the models seen the datasets?

First checked 2026-11-03, after the supervisor asked on 2 November whether the models have seen the
datasets, and whether to keep only models released before them. Checked against primary sources and
extended on 2026-11-06. Sections marked "(checked 2026-11-06)" are new or corrected. The decision
to keep the generators was added on 2026-11-12.

## Verdict

| | Embedding models | Generators |
|---|---|---|
| **RepLiQA (`repliqa_4`)** | Not contaminated. All ten roster models were published before 9 June 2025. No later model names RepLiQA. Strong evidence. | No evidence of contamination, but it can't be ruled out. None of the three discloses RepLiQA, and their training could have reached it in time. The trial run's No-Context score is no higher than those of models that could not have seen RepLiQA. Medium evidence. |
| **MIRAGE** | Contaminated for NQ queries. Every roster model fine-tuned on NQ's training split, which holds about 38% of the sample verbatim. Strong evidence. | Contaminated through world knowledge. All sources and Wikipedia predate every model, and GPT-4o answers 45.82% without context. Strong evidence. |

What to do:

1. **No release-date filter.** On RepLiQA the embedding models already pass it. A generator filter
   would work there and leaves a usable line-up (see "The date filter"), but the evidence gives no
   reason to need it. On MIRAGE no model would pass, so the filter is impossible.
2. **Per-generator No-Context restriction** as a sensitivity analysis, as proposed on 2026-11-03.
   It removes the consequence of any contamination, whatever its source.
3. **A cheap control that settles the RepLiQA question.** Run No-Context once on the 1,400 RepLiQA
   queries with `qwen3:8b`, published 2025-04-27, before `repliqa_4`, and from the same family as
   `qwen3.5:9b`. If the three generators do not clearly beat this clean floor, contamination is
   ruled out empirically. If one does, restrict or replace that generator.
4. **Report MIRAGE by source**, the NQ slice against the PopQA slice.

The filter is therefore **not needed** for RepLiQA, though without the control in 3 that is not
fully proven. For MIRAGE it is **not possible**. Judges are not a concern (see "Judges").

## Decision: the three generators stay (2026-11-12)

`nemotron-3-nano:4b`, `qwen3.5:9b` and `granite4.1:30b` are kept. No generator is replaced by one
released before `repliqa_4`, and none is added. Recorded as decision 17 in the spec amendments.

The options weighed were replacing all three (Phi-4-mini 3.8B, Granite 3.3 8B, Qwen3 32B, see "The
date filter"), replacing two and keeping Granite 4.1, and adding `qwen3:8b` as a fourth generator.

### The argument

A generator that had learned the `repliqa_4` documents would reproduce their facts without context.
The test run shows the opposite. All numbers are means over the 1,400 RepLiQA queries per generator,
from `hpc-results/arena-data/repliqa/trials.csv`.

| Generator | Condition | Token recall | Containment | Exact match | Judged correct |
|---|---|---|---|---|---|
| `granite4.1:30b` | No-Context | 0.138 | 0.010 | 0.007 | 0.311 |
| `nemotron-3-nano:4b` | No-Context | 0.177 | 0.009 | 0.006 | 0.308 |
| `qwen3.5:9b` | No-Context | 0.135 | 0.008 | 0.007 | 0.263 |
| `granite4.1:30b` | Oracle | 0.616 | 0.199 | 0.171 | 0.964 |
| `nemotron-3-nano:4b` | Oracle | 0.549 | 0.164 | 0.149 | 0.947 |
| `qwen3.5:9b` | Oracle | 0.642 | 0.219 | 0.189 | 0.950 |

1. **The reference answer is almost never reproduced.** Without context it appears in about 1% of
   the answers of each generator, against 16% to 22% when the gold chunk is given. Containment and
   exact match need no judge, so judge leniency cannot explain them.
2. **Token recall sits in the range of guessing.** The RepLiQA paper reports No-Context recall of
   8.59% to 34.67% on `repliqa_0` for models released before that split
   ([paper][rq-paper], Appendix A), with Llama 3 8B Instruct at 19.43%. The three generators reach
   0.135 to 0.177.
3. **The judged No-Context accuracy is inflated by the judges.** The 26% to 31% above come from the
   test run's judge prompt (`26e8b947350e`). Of 42 accepted RepLiQA No-Context answers, the author
   marked 18 incorrect (`judge-leniency-check.md`). That puts the accuracy near 17%.
4. **The accepted answers are guesses.** The RepLiQA answers the author marked correct follow from
   the question ("A major data breach was avoided", "Civil rights activism"). Where the reference
   holds an invented name, the generators did not give it. For the 'Green Ambassador Program' the
   answer was "a community beautification education program", and for the 'Riverdale Multisport
   Complex' it was "A cross-training center".
5. **Contamination would work against the findings.** A generator that knows an answer is correct
   after a miss, so the difference between hit and miss trials shrinks. A positive result holds
   despite that. Only the equivalence claims could be helped by it.
6. **A swap costs more than it gains.** It needs all generation and judging again and a new label
   sample, and it removes the generators released in 2026 from the thesis. On MIRAGE it changes
   nothing, because no model passes a date filter there.

### What the argument does not show

- It shows no sign of memorisation. It cannot rule out that a generator knows a small share of the
  documents. Only a release date before 2025-06-09 gives a guarantee.
- The comparison with the paper is indirect. Its models answered `repliqa_0`, and `token_recall` in
  `arena/metrics.py` drops stopwords, which the paper's recall may not.
- No generator released before `repliqa_4` answered these queries. The `qwen3:8b` control
  (Verdict, point 3) was not run and stays optional.
- Points 3 and 4 rest on 42 answers labelled by one rater.

### What follows

- The thesis names this as a limitation in Section 3.4 and reports No-Context per generator.
- The No-Context restriction (Verdict, point 2) would protect the equivalence claims. It is not in
  `analysis-plan.md` and is not decided.
- If a guarantee is required, the line-up under "The date filter" replaces all three generators.

### Newer generators (checked 2026-11-12, not decided)

The argument above does not depend on a date, so newer generators are possible in principle. Newer
models exist at each size step (Hugging Face `createdAt`; all tags are in the Ollama library).

| Size step | Candidate | Hugging Face `createdAt` | Ollama tag |
|---|---|---|---|
| ~4B | NVIDIA Nemotron 3.5 Bolt E4B | 2026-10-05 | `nemotron-3.5-bolt:e4b` |
| ~9B | Granite 4.2 8B | 2026-08-07 | `granite4.2:8b` |
| ~30B | Qwen3.8 27B | 2026-08-05 | `qwen3.8:27b` |
| ~30B (alt.) | Granite 4.2 30B | 2026-08-07 | `granite4.2:30b` |

Qwen has no model newer than Qwen3.5 at the 9B step. The cards of these models were not read, so
their training data, cutoffs and thinking modes are unchecked. The evidence above belongs to the
current three and does not carry over. A newer model had more time to meet the data: `repliqa_4` has
been public since 2025-06-09, and the re-hosted copy appeared on 2026-04-24, after the current three
were released and before all of these.

## Two different questions

- **Did an embedding model train on the data?** Then its retrieval scores are inflated on that data.
  This favours some models in sub-question 1. It does not change what a retrieved gold chunk does
  for the generator, so the main question is mostly unaffected.
- **Does a generator know the answer?** Then it can answer correctly after a miss, which weakens
  the link between a hit and a correct answer. This affects the main question, even when every
  generator knows the same answers. The effect makes the link weaker for all of them. It does not
  cancel out.

## What the datasets do against contamination (checked 2026-11-06)

### RepLiQA

The split dates come from the dataset repository's commit history, read with the Hugging Face API
([commits][rq-commits]). They match the card's "Update plan" ([card][rq-card]).

| Split | First commit containing it | Card date |
|---|---|---|
| `repliqa_0` | 2024-06-11 | 12 June 2024 |
| `repliqa_1` | 2024-12-09 | 9 December 2024 |
| `repliqa_2` | 2025-02-10 | 10 February 2025 |
| `repliqa_3` | 2025-04-14 | 14 April 2025 |
| `repliqa_4` | 2025-06-09 (12:55 UTC) | 9 June 2025 |

- **The only measure is the staggered release.** The paper calls it "merely delaying the risk of
  leakage" ([paper][rq-paper], §1 and §3 "Release Schedule and Potential Leaks"). The authors say
  they "make efforts to limit the exposure" to scraping, without saying what those efforts are.
- **No canary string.** Neither the paper nor the card contains one (text search, 2026-11-06).
- **No licence restriction and no opt-out.** The data is CC BY 4.0. The authors "do not impose
  additional legal restrictions" on training and only "kindly ask users to refrain from training on
  RepLiQA" ([paper][rq-paper], §3). The repository is not gated ([API][rq-api]).
- **Known early exposure covers only `repliqa_0`.** The authors ran their experiments through
  commercial APIs, so they treat `repliqa_0` as "potentially leaked in late May 2024". Ten
  `repliqa_0` documents were sent to online APIs as early as January 2024 ([paper][rq-paper], §1 and
  Appendix C). All their experiments used `repliqa_0`, so `repliqa_4` had no such exposure.
- **No follow-up on its own contamination.** The paper is v2 of 2024-11-05. The card's last text
  change was on 2025-02-11, and the authors have published no follow-up. The paper promises
  maintenance "until at least the end of 2025".
- **Copies exist.** `ayanmukherjee/repliqa-4-company-policies-answerable` re-hosts part of
  `repliqa_4` since 2026-04-24 ([HF search][rq-search]). Since 2025-06-09 the data is also crawlable
  through the dataset viewer.

### MIRAGE

- **No protective measure.** The paper names data contamination as a limitation. Models "may have
  been exposed to parts of the dataset during pre-training or fine-tuning", and the authors
  suggest "temporal splits" for future versions ([paper][mirage-paper], Limitations). Their
  "careful dataset partitioning" is not described further, and §3 states no source split.
- **The only filter is about difficulty.** It drops queries that Llama-3.1-8B-Instruct answers
  without context (§3.4, step 2). That removes what one 2024 model knows, not what later models know.
- MIRAGE itself is Apache-2.0, ungated, with no canary. It was uploaded on 2025-05-15
  ([commits][mirage-commits]), and the paper first appeared on arXiv on 2025-04-23. Its chunks come
  from the enwiki dump of 2024-09-01 (§3.2).
- **Its sources were public years before any model used here.** TriviaQA appeared on arXiv on
  2017-05-09, DROP on 2019-03-01, NQ in TACL in 2019 (NQ-open: arXiv 2019-06-01), PopQA on
  2022-12-20 and IfQA on 2023-05-23 ([arXiv API][arxiv-api]).

## Embedding models

Source: MTEB model metadata (`mteb` 2.26.31, `release_date` and `training_datasets`). Rerun with
`training-data-overlap/meta.py`. Checked against model cards and papers on 2026-11-06 with
`training-data-overlap/cards.py` and the papers linked in the last column.

| Model | Block | Released | NQ in training | Primary source for the training data |
|---|---|---|---|---|
| all-MiniLM-L6-v2, all-MiniLM-L12-v2, all-mpnet-base-v2 | 0 | 2021-08-30 | yes | card metadata lists `natural_questions`, `trivia_qa`, `ms_marco` |
| e5-small-v2 | 0 | 2024-02-08* | yes | E5 paper: fine-tuned on NLI, MS-MARCO and NQ ([2212.03533][e5]) |
| gte-small | 0 | 2023-07-27 | yes | GTE paper: MS MARCO, NQ, SNLI, FEVER, Quora and others ([2308.03281][gte]); not in MTEB metadata |
| bge-small/base/large-en-v1.5 | 0 | 2023-09 | yes (MTEB only) | the C-Pack paper names no English training set ([2309.07597][bge]); MTEB metadata only |
| nomic-embed-text-v1.5 | 0 | 2024-02-10 | yes | Nomic paper: MSMarco, NQ, NLI, HotpotQA, FEVER and more ([2402.01613][nomic]) |
| Qwen3-Embedding-0.6B | 0 | 2025-06-05 | yes | Qwen3-Embedding paper, Table 6: MS MARCO, NQ, HotpotQA, NLI and more ([2506.05176][qwen-emb]) |
| Qwen3-Embedding-4B, -8B | 1 | 2025-06-05 | yes | same paper |
| granite-embedding-small-english-r2 | 1 | **2025-08-15** | yes | paper: all tasks zero-shot "except for NQ, Hotpot, FEVER" ([2508.21085][granite-emb]) |
| Tarka-Embedding-150M-V1 | 2 | **2025-11-04** | MTEB says yes; card unverifiable | card: distilled from embeddinggemma-300m on 2B tokens of unlabelled text from unnamed "open source datasets" |
| MongoDB/mdbr-leaf-mt | 1 | **2025-08-27** | – | distilled from a teacher model ([2509.12539][leaf]); no QA training set named |
| codefuse-ai/F2LLM-v2-8B | 2 | **2026-03-09** | yes | the released training data (`codefuse-ai/F2LLM-v2`, 502 files) has `natural_questions`, `triviaqa`, `hotpotqa` |
| other block 1 and 2 models | 1, 2 | 2019-11 to 2025-02 | varies | MTEB metadata only |

\* MTEB's date; e5-v2 was published in 2023. Either way it is before `repliqa_4`.

- `repliqa_4` was released on 2025-06-09. All ten roster models were released before it, so none
  of the confirmatory models can have trained on it. Qwen3-Embedding is the closest: the repository
  was created on 2025-06-03 and the paper appeared on 2025-06-05.
- Four models of blocks 1 and 2 were released later (bold). Hugging Face `createdAt` gives slightly
  different dates (granite-r2 2025-07-17, mdbr-leaf-mt 2025-08-12), still after `repliqa_4`. None of
  their cards or papers names RepLiQA, MIRAGE or PopQA (text search, 2026-11-06). F2LLM-v2's
  released training data has no file for any of the three. No model on the Hub declares
  `ServiceNow/repliqa`, `nlpai-lab/mirage` or `akariasai/PopQA` as training data
  ([HF API][hf-filter]). Since 2026-11-06 every block enters every analysis, so these four count in
  the main question and sub-question 1. Dropping them is a filter at analysis time and needs no rerun.
- **Correction.** The 2026-11-03 table said "yes (paper)" for HotpotQA in gte-small. The GTE paper
  names FEVER as training data but HotpotQA only in its evaluation table. For bge-v1.5 NQ rests on
  MTEB metadata alone.
- The earlier splits `repliqa_0` to `repliqa_3` hold different fictional documents, so training on
  them gives no answers to `repliqa_4`.

## MIRAGE queries are NQ training questions

MIRAGE does not say which split its queries come from (checked §3 and the appendices of
arXiv 2504.17137). Matching normalised question text against `google-research-datasets/nq_open`
(`training-data-overlap/nq_overlap.py`, `sample_nq.py`):

| | Queries | From NQ | Verbatim in NQ-open train | in NQ-open validation |
|---|---|---|---|---|
| MIRAGE, all | 7,560 | 3,578 | 2,976 (83% of NQ) | 29 |
| Thesis sample | 1,400 | 659 | 537 (38% of the sample) | – |
| Confirmation set | 1,250 | 581 | 473 (38%) | – |

The 573 NQ queries not found in NQ-open are likely NQ training questions with long answers, which
NQ-open drops (unchecked). NQ's training split is in the training data of every roster model, so
for about 38% of the MIRAGE sample the embedding models were fine-tuned on the same question,
paired with a Wikipedia passage that answers it. PopQA (561 queries in the sample) has no training
split, and no model card or paper checked lists it.

## Generators (checked 2026-11-06)

| Generator (Ollama) | Hugging Face repo, `createdAt` | Card release date | Stated cutoff | Disclosed training data |
|---|---|---|---|---|
| `nemotron-3-nano:4b` | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, 2026-03-07 | 16 March 2026 | "pretraining data has a cutoff date of September 2024" | full source list on the card, see below |
| `qwen3.5:9b` | `Qwen/Qwen3.5-9B`, 2026-02-27 | – | not disclosed | not disclosed |
| `granite4.1:30b` | `ibm-granite/granite-4.1-30b`, 2026-04-06 | 29 April 2026 | not disclosed | categories and shares only |

Sources: the model cards ([Nemotron][nemo-card], [Qwen3.5][qwen-card], [Granite 4.1][granite-card],
[Granite 4.1 base][granite-base-card]) and IBM's release article on its Hugging Face organisation
([Granite 4.1][granite-blog]).

- **Nemotron 3 Nano 4B** is compressed from Nemotron-Nano-9B-v2 with NVIDIA's Elastic framework
  (card, model overview). The card states a pretraining cutoff of September 2024 but also lists
  English Common Crawl snapshots up to CC-MAIN-2025-13 (March 2025). Multilingual snapshots run up
  to CC-MAIN-2025-18 (April 2025), Wikimedia was collected on 2025-04-23, and an "English Common
  Crawl 1.1" (snapshots not given) and many post-training sets on 2025-10-02. The stated cutoff
  therefore understates how recent the data is. RepLiQA, MIRAGE, PopQA, NQ and TriviaQA appear
  nowhere in the card's dataset tables. HotpotQA and SQuAD 2.0 do (collected 2025-10-02).
  The data collected on 2025-10-02 postdates `repliqa_4`, so RepLiQA could have entered through a
  crawl, but nothing says it did.
- **Qwen3.5 9B.** Neither the model card, the base model card nor the GitHub README states a cutoff
  or a data list. The release article (qwen.ai/blog?id=qwen3.5) only renders with JavaScript and
  could not be read. No technical report for the Qwen3.5 text models is on arXiv (search,
  2026-11-06). Only Qwen3.5-Omni has one.
- **Granite 4.1 30B.** About 15T tokens in five phases. The cards and IBM's article give only data
  categories and shares (CommonCrawl-HQ, code, math, synthetic and others). They give no cutoff and
  no named datasets. The SFT data is "publicly available datasets with permissive license", internal
  synthetic data and human-curated data. RepLiQA is CC BY 4.0, so it is a permissive candidate in
  principle.
- **Searching the released training sets for RepLiQA text failed.** `training-data-overlap/
  nvidia_search.py` searches NVIDIA's public post-training sets for strings from `repliqa_0` and
  `repliqa_4` through the Hugging Face dataset-viewer search. On 2026-11-06 the endpoint answered
  every anonymous request, including the RepLiQA positive control, with "Authentication check ...
  failed". It needs a rerun with a Hugging Face token. `Nemotron-Post-Training-Dataset-v2` is gated.

All three generators were published after `repliqa_4` and after every source of MIRAGE. Release
date is a weak proxy. Only Nemotron states a cutoff, and its own source list contradicts it.

## Judges (checked 2026-11-06)

Judge contamination is not a concern. A judge compares the generator's answer with the reference
answer it is given. It does not need to know the answer, and knowing it changes nothing when the
reference is in the prompt. The remaining risk is on MIRAGE: a judge might accept a world-knowledge
answer that differs from the reference. That is a judge-accuracy question for the κ validation,
not a contamination question.

## Published evidence on RepLiQA contamination (checked 2026-11-06)

- **None found.** Semantic Scholar lists 38 papers citing RepLiQA ([S2 API][s2-cites]). None
  measures whether released LLMs have memorised RepLiQA. Those that use it as clean data assume
  it is unseen. For example, arXiv 2503.16402 picks it because its "recent release ... and
  non-factual nature ensure" no contamination, and then contaminates models on purpose to test
  mitigation strategies. MemoReason (arXiv 2609.35312) cites it only as related work.
- **The best clean baseline is in the RepLiQA paper.** No-Context token recall on `repliqa_0` ranges
  from 8.59% (GPT-4o) to 34.67% (GPT-3.5 Turbo Instruct); Llama 3 8B Instruct reaches 19.43%
  ([paper][rq-paper], Appendix A, no-context table). These models were released before
  `repliqa_0`, so this is what guessing alone achieves.
- **The repo's own evidence.** In the trial run, `qwen3.5:9b` on 150 `repliqa_4` queries reached
  No-Context token recall 0.147 and judged accuracy 22.7% (`trial-run.md`, table under step 3 and
  finding 4). The token recall sits inside the clean range above. Reading all 34 correct answers
  showed generic, guessable answers and about 8 lenient verdicts, not recalled facts. This is one
  generator on 150 queries, and the paper's recall may tokenise differently. It is consistent with
  no contamination, but does not prove it. The `data/practice` runs use tiny stand-in generators
  and say nothing about the three real ones.

## The date filter (checked 2026-11-06)

**Embedding models on RepLiQA.** All of block 0 stays. Of blocks 1 and 2, granite-embedding-small-
english-r2, Tarka, mdbr-leaf-mt and F2LLM-v2-8B would drop out. Since 2026-11-06 all blocks enter
every analysis, so this would change the model set of the main question and sub-question 1. None of
the four lists RepLiQA, so there is no reason to drop them.

**Generators on RepLiQA.** All three current generators would drop out. A line-up of three
families, sized as now and none from a judge family (gemma, llama, mistral; `check_families` in
spec amendments §0), still exists. Dates are Hugging Face `createdAt`; all tags are in the Ollama library.

| Size step | Candidate | Hugging Face `createdAt` | Ollama tag |
|---|---|---|---|
| ~4B | Phi-4-mini-instruct (3.8B) | 2025-02-19 | `phi4-mini:3.8b` |
| ~4B (alt.) | Qwen3-4B | 2025-04-27 | `qwen3:4b-q4_K_M` |
| ~9B | Qwen3-8B | 2025-04-27 | `qwen3:8b` |
| ~9B (alt.) | Granite-3.3-8B-Instruct | 2025-04-09 | `granite3.3:8b` |
| ~30B | Qwen3-30B-A3B or Qwen3-32B | 2025-04-27 | `qwen3:30b-a3b-q4_K_M`, `qwen3:32b` |

**Pin the Qwen3 tags.** In the Ollama library, `qwen3:4b` and `qwen3:30b` now point to the July 2025
"2507" updates, which postdate `repliqa_4`. `qwen3:4b` has the same digest as
`qwen3:4b-thinking-2507-q4_K_M` (`359d7dd4bcda`), and `qwen3:30b` the same as
`qwen3:30b-a3b-thinking-2507-q4_K_M` (`ad815644918f`). The April 2025 weights are
`qwen3:4b-q4_K_M` (`2bfd38a7daaf`) and `qwen3:30b-a3b-q4_K_M` (`0b28110b7a33`), both with the
original 40K context. `qwen3:8b` (`500a1f067a9f`) and `qwen3:32b` (`030ee887880f`) had no 2507
update and are the April weights ([Ollama tags][ollama-qwen3], checked 2026-11-06). Check the digest
of every filtered model at pull time, since a tag can move after its release date.

Qwen3 covers all three sizes, so one lineup could be Phi-4-mini 3.8B, Granite-3.3 8B and
Qwen3-32B. A model whose weights were public before 2025-06-09 cannot have trained on `repliqa_4`,
because no `repliqa_4` text had been released or sent to an API before then. On RepLiQA the filter
works as a guarantee. It costs the newer generators and a rerun of the generation and judging steps.

**MIRAGE.** No model passes, because every source dates from 2017 to 2023 and every model trained
on Wikipedia. The filter cannot be applied.

**Is it needed?** No. Three findings speak against it.

1. No disclosed training mix contains RepLiQA. No Hub model declares it, and no paper reports
   contamination.
2. The one measured generator scores no higher without context than models that cannot have seen
   the data.
3. The No-Context restriction removes whatever a generator knows, whether from contamination or
   from guessing. A date filter only removes contamination, and only on RepLiQA.

Two gaps remain. Qwen3.5 and Granite 4.1 disclose no cutoff, and Nemotron's data runs to October
2025. Recommendation 3 under "Verdict" closes both gaps cheaply, without changing the line-up.

## What this suggests

1. Do not filter models by release date. For RepLiQA the roster already passes the test. For MIRAGE
   no model would pass. For generators, a date shows only that a model could have seen the data,
   while No-Context shows whether it answers without retrieval, which is what affects the result.
2. Restrict to the queries a generator gets wrong under No-Context, per generator, and estimate the
   main question again on them. No-Context does not depend on the retriever, so it is fixed before
   any within-query comparison and selecting on it biases none of them.
3. Report MIRAGE by source, the NQ slice against the PopQA slice. It separates the queries the
   embedding models trained on from those they did not.
4. Run the `qwen3:8b` No-Context control on RepLiQA (Verdict, recommendation 3) and compare each
   generator's No-Context accuracy with it.

None of 2 to 4 is in `analysis-plan.md`. As sensitivity analyses they need a recorded decision
before ticket 19, or they are reported as exploratory.

[rq-commits]: https://huggingface.co/api/datasets/ServiceNow/repliqa/commits/main
[rq-card]: https://huggingface.co/datasets/ServiceNow/repliqa
[rq-api]: https://huggingface.co/api/datasets/ServiceNow/repliqa
[rq-paper]: https://arxiv.org/html/2406.11811v2
[rq-search]: https://huggingface.co/api/datasets?search=repliqa
[mirage-paper]: https://arxiv.org/html/2504.17137
[mirage-commits]: https://huggingface.co/api/datasets/nlpai-lab/mirage/commits/main
[arxiv-api]: https://export.arxiv.org/api/query?id_list=1705.03551,1903.00161,1906.00300,2212.10511,2305.14010
[e5]: https://arxiv.org/abs/2212.03533
[gte]: https://arxiv.org/abs/2308.03281
[bge]: https://arxiv.org/abs/2309.07597
[nomic]: https://arxiv.org/abs/2402.01613
[qwen-emb]: https://arxiv.org/abs/2506.05176
[granite-emb]: https://arxiv.org/abs/2508.21085
[leaf]: https://arxiv.org/abs/2509.12539
[hf-filter]: https://huggingface.co/api/models?filter=dataset:ServiceNow/repliqa
[nemo-card]: https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
[qwen-card]: https://huggingface.co/Qwen/Qwen3.5-9B
[granite-card]: https://huggingface.co/ibm-granite/granite-4.1-30b
[granite-base-card]: https://huggingface.co/ibm-granite/granite-4.1-30b-base
[granite-blog]: https://huggingface.co/blog/ibm-granite/granite-4-1
[s2-cites]: https://api.semanticscholar.org/graph/v1/paper/arXiv:2406.11811/citations
[ollama-qwen3]: https://ollama.com/library/qwen3/tags
