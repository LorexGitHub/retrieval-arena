# What does a small trial run show about how the harness validates embedding models?

Ran 2026-10-08 on branch `develop` (commit 8ccc037) on the thesis PC: an RX 6700 XT for Ollama, CPU for embeddings, and 32 GB of RAM. [trial-run/run.ps1](trial-run/run.ps1) has the exact commands. It is RUNNING-v2 step 3 on a smaller roster, writing to `data/v2-trial/` and sharing `data/v2/cache/`, so the main run reuses the corpus vectors. Outputs:

- [trial-run/analysis_v2_trial.md](trial-run/analysis_v2_trial.md) is `notebooks/analysis_v2.ipynb`, executed unchanged on the trial data.
- [trial-run/walkthrough.md](trial-run/walkthrough.md) traces single questions through every condition.
- [trial-run/truncation.md](trial-run/truncation.md) is the max-length probe.

## Question

How does the project grade each embedding model, why is it done that way, and what does a real run look like?

## Answer

The project grades each model by the answers it leads to, not by its retrieval score. Every condition answers the same 150 RepLiQA questions:

- 5 retrievers: BM25, all-MiniLM-L6, all-MiniLM-L12, bge-small and bge-base.
- 2 anchors: Oracle, which gets the gold chunks, and No-Context, which gets nothing.

A fixed generator, qwen3.5:9b at temperature 0, answers from the top 5 chunks. A judge from a different model family, gemma4:12b, marks each answer correct or incorrect against the reference answer. That gives 1050 trials, and all 1050 were judged.

Each model is then validated in three ways:

1. **Headroom share.** Where does the model sit between No-Context and Oracle?
2. **Paired tests.** Is model A better than model B on the same questions?
3. **Predictive validity.** How well do the retrieval metrics predict whether the answer is correct?

All of this only means something if the judge agrees with a human. That check, Cohen's κ ≥ 0.667 on 120 hand-labelled trials, is prepared but needs your labels.

On this trial, Hit@5 predicts answer correctness best (r = 0.825). BM25 scores highest of the retrievers: 0.913 correct against 0.800 for the best embedding model. That is a point estimate only, because the pairwise test covers embedding models, not BM25. A BM25 lead on RepLiQA is expected: its question writers were told to use proper nouns and specific details ([model-validation.md](model-validation.md)). bge-small and bge-base cannot be told apart. MiniLM-L12 comes last. That follows from the documented choice to run each model at its own max length, which is 128 tokens for MiniLM-L12, against 250-word chunks. Re-embedded at 512 tokens, its Hit@5 over all 700 sampled questions rises from 0.494 to 0.730 (finding 1).

## How a model is graded, step by step

Every number below comes from `data/v2-trial/repliqa/trials.parquet` through the notebook or `walkthrough.py`. Brackets are 95% intervals from resampling queries.

### 1. Retrieval is scored against gold chunks

Each retriever ranks all 15,660 chunks for each question. The harness compares the top 5 with the question's gold chunks, which are the 250-word windows that contain the answer passage.

| condition | Hit@5 | MRR@5 | nDCG@5 |
|---|---|---|---|
| bm25 | 0.940 | 0.880 | 0.854 |
| bge-base | 0.833 | 0.688 | 0.679 |
| bge-small | 0.820 | 0.684 | 0.675 |
| minilm-l6 | 0.773 | 0.583 | 0.600 |
| minilm-l12 | 0.527 | 0.422 | 0.400 |

**Why.** These are the standard metrics the exposé names. In this design they are not the verdict on a model. They are the *predictors* the thesis tests.

### 2. A fixed generator answers from the top 5 chunks

Only the context changes between conditions. The prompt, model, temperature and seed stay fixed (`arena/generate.py:27-53`, `arena/config.py:24-26`). So any difference in answers comes from retrieval.

**Why.** It isolates the embedding model as the only cause, which is what "how does the choice of embedding model affect the output" needs.

### 3. A judge grades each answer correct or incorrect

The judge sees the question, the reference answer and the candidate answer. It does not see the context or which model retrieved it (`arena/prompts.py:23-36`). Example from [walkthrough.md](trial-run/walkthrough.md), question `aomvektu-q1`, "On which date did Cynthia Robinson encounter the Phantom Procession?" (reference: October 14th, 2023):

| condition | first gold rank | answer | judge |
|---|---|---|---|
| no_context | | October 28, 1997 | incorrect |
| oracle | | October 14th, 2023 | correct |
| bm25 | 19 | The provided text does not mention Cynthia Robinson ... | incorrect |
| bge-base | 4 | October 14, 2023 | correct |
| bge-small | 9 | The provided text does not mention a person named Cynthia Robinson ... | incorrect |
| minilm-l6 | 3 | October 14, 2023 | correct |

**Why a binary judge rather than token overlap.** Token recall rewards wording, not correctness. In this run, 76 trials over 38 questions were judged correct with token recall below 0.3. 24 of them are No-Context answers, covered in finding 4. On my reading, most of the other 52 are short answers or paraphrases the judge is right to accept, such as "Kimchi Tacos", "Cyber Storm" and "They use AR sparingly and purposefully". A few are only partial, such as `eumdoisu-q3` "A data breach." against "A potential data breach was averted due to the blockchain's security protocols". Exact match, containment, token recall, ROUGE-L and semantic similarity are still stored for every trial as sensitivity outcomes.

| condition | judge correct | token recall | ROUGE-L | semantic similarity |
|---|---|---|---|---|
| oracle | 0.960 | 0.675 | 0.655 | 0.798 |
| bm25 | 0.913 | 0.654 | 0.612 | 0.790 |
| bge-base | 0.800 | 0.592 | 0.540 | 0.712 |
| bge-small | 0.800 | 0.590 | 0.541 | 0.729 |
| minilm-l6 | 0.720 | 0.559 | 0.510 | 0.698 |
| minilm-l12 | 0.513 | 0.418 | 0.371 | 0.564 |
| no_context | 0.227 | 0.147 | 0.173 | 0.488 |

The four measures in this table order the conditions almost the same way, and the judge spreads them furthest apart. Exact match and containment are coarser: both put BM25 above Oracle and MiniLM-L6 above bge-base.

### 4. Each model gets a headroom share between No-Context and Oracle

Headroom is Oracle minus No-Context: 0.960 − 0.227 = **0.733** [0.660, 0.807]. A model's share is how much of that gap it closes. The notebook plots this as a forest plot.

![Headroom share per condition](trial-run/analysis_v2_trial_files/analysis_v2_trial_6_0.png)

| condition | headroom share |
|---|---|
| bm25 | 0.936 |
| bge-base, bge-small | 0.782 |
| minilm-l6 | 0.673 |
| minilm-l12 | 0.390 |

The spread between the best and worst embedding model is S = 0.391 [0.291, 0.530].

**Why.** This answers sub-question TF1: how much of the reachable answer quality depends on the embedding model? The anchors make the share comparable across datasets. The worst and best models are re-chosen in every resample, which guards against the winner's curse.

### 5. Models are compared in pairs on the same questions

For each pair, the harness takes the per-question difference in correctness and runs a sign-flip permutation test. It adds Holm correction across pairs, and a verdict against a smallest effect of interest of 0.05 (`arena/stats.py:142-180`).

| pair | difference | 95% CI | Holm p | verdict |
|---|---|---|---|---|
| bge-base vs minilm-l12 | +0.287 | [0.200, 0.373] | 0.0006 | A better |
| bge-small vs minilm-l12 | +0.287 | [0.200, 0.373] | 0.0006 | A better |
| minilm-l6 vs minilm-l12 | +0.207 | [0.120, 0.293] | 0.0006 | A better |
| bge-base vs minilm-l6 | +0.080 | [0.000, 0.160] | 0.178 | A non-inferior |
| bge-small vs minilm-l6 | +0.080 | [0.007, 0.153] | 0.178 | A non-inferior |
| bge-base vs bge-small | 0.000 | [−0.067, 0.067] | 1.000 | inconclusive |

**Why.** Every model answers the same questions, so paired differences remove question difficulty. The permutation test needs no normality assumption. Holm keeps the false-positive rate fixed across many pairs. The SESOI verdicts separate "no difference shown" from "shown to be equivalent". At 150 questions, bge-base and bge-small are inconclusive, not equal.

### 6. Do the retrieval metrics predict answer quality? (main question)

This uses the retriever trials only. The harness correlates each metric with the judge verdict, both pooled over all trials and within each question (`arena/stats.py:209-256`).

| metric | Pearson r [95% CI] | within-question r | R² within |
|---|---|---|---|
| Hit@5 | **0.825** [0.748, 0.895] | 0.844 | 0.713 |
| nDCG@5 | 0.740 [0.658, 0.806] | 0.777 | 0.604 |
| Precision@5 | 0.734 [0.661, 0.804] | 0.812 | 0.659 |
| MRR@5 | 0.687 [0.606, 0.756] | 0.701 | 0.491 |

Hit@5 explains more variance than MRR@5 (ΔR² 0.210 [0.151, 0.268]) and nDCG@5 (0.134 [0.074, 0.190]). The raw split is even plainer: P(correct | gold in top 5) = 0.940 over 584 trials, and P(correct | miss) = 0.078 over 166. At the model level, mean Hit@5 and mean correctness rank the 5 retrievers almost the same way (Spearman 0.975).

**Why.** This is the exposé's add-on question, "which metric correlates most with final generation quality", and the current main question. The within-question correlation answers "if the same question gets better retrieval, does its answer get better?" That keeps the result from depending on easy questions simply being easy for everyone.

### 7. Where does better retrieval stop paying off? (TF2)

| rank of first gold chunk | 1 | 2 | 3 | 4 | 5 | miss |
|---|---|---|---|---|---|---|
| trials | 430 | 74 | 32 | 26 | 22 | 166 |
| correct (question-adjusted) | 0.867 | 0.909 | 0.887 | 0.888 | 0.858 | 0.312 |

Whether the gold chunk lands at rank 1 or rank 5 makes no visible difference. What matters is whether it is in the top 5 at all. That is why Hit beats MRR and nDCG: the generator reads all 5 chunks, so a metric that rewards rank 1 over rank 4 measures something the answer does not depend on.

### 8. The judge itself is validated

- **Agreement with a human.** `annotate --make` drew 30 dev and 120 val trials, stratified across conditions and blind to condition and verdict. They are in `data/v2-trial/repliqa/annotation.csv`. `agreement` computes Cohen's κ on val against the 0.667 floor. Only you can label it, so κ is not computed here.
- **Test-retest.** The judge re-scored the 150 items and agreed with itself on 150 of 150 (`test_retest_identical 1.0`).

**Why.** Everything above rests on the judge's verdicts. If the judge disagrees with a human, every headroom share and correlation inherits that error.

## Findings

1. **Each model's own max length decides MiniLM-L12's rank, and the docs disagree on what is intended.** `spec-v2.md:34` says "max length 512". `comparing-embedding-models.md:100` and `embedding-runtime.md:40` say each model's own truncation from its sentence-transformers config. The code, like the pilot before it, applies 512 as a cap only (`retrieve.py:38-39`). So MiniLM-L12 keeps 128 tokens and MiniLM-L6 keeps 256, while the median chunk is 318 tokens. 91% of chunks are longer than 128 and 82% longer than 256. MiniLM-L12 embedded the corpus as fast as MiniLM-L6 (58.5 vs 57.9 chunks/s) despite twice the layers. [truncation.md](trial-run/truncation.md) re-embedded the corpus at 512 and scored all 700 sampled questions:

   | model | Hit@5 as run | Hit@5 at 512 | MRR@5 as run | MRR@5 at 512 |
   |---|---|---|---|---|
   | minilm-l12 | 0.494 | **0.730** | 0.387 | 0.578 |
   | minilm-l6 | 0.713 | **0.746** | 0.555 | 0.589 |

   So the trial ranks partly measure chunk length against max length, not only embedding quality. This is retrieval only; I did not rerun generation at 512. mpnet ships with 384 tokens and would be cut too; I did not measure it. This is a methodology call for you. I kept the documented behaviour, each model at its own length, so `develop` is unchanged and the trial numbers above use it. In that case the thesis should report the truncation as part of what choosing a model means with 250-word chunks. The alternative is on branch `option/max-length-512` (commit c341064, test first): every model at 512 and a new cache key. To switch, merge that branch.
2. **The vector cache key does not record the real max length.** `EmbeddingSpec.fingerprint()` always writes `len=512` (`config.py:46`), even for MiniLM-L12 at 128. That is harmless while the truncation rule stays as it is. Any change to it would silently reuse the old vectors in `data/v2/cache/`. The option branch changes the key to `max_len=512`. I checked that its MiniLM-L12 key differs from the cached file in `data/v2/cache/repliqa/`. The cost is recomputing every cached model once, including bge-base (37 min). The key still comes from the constant rather than the loaded model, and no test covers it.
3. **The abstention flag missed almost every refusal.** When retrieval misses, qwen3.5 answers "The provided text does not mention ...". `ABSTAIN_RE` does not match that, so `abstained` read 0.000 to 0.020 per condition. With the fix on branch `fix/abstention-regex` (commit 0ed8889, test first), the rates are 4% (BM25), 11 to 14% (bge), 18% (MiniLM-L6) and 39% (MiniLM-L12). 73% of retrieval misses end in a refusal rather than a guess. The fixed rule flags 132 answers, 124 of them new. 4 of the new ones were judged correct. 3 are hedged answers that still contain the answer ("does not mention X; it only states ..."). The fourth is a correct refusal of the unanswerable question in finding 11. The test cases are modelled on the outputs I saw, so other refusal wordings may still slip through. The judge verdicts never depended on this flag.
4. **No-Context gets 22.7% right on a "fictional" dataset.** I read all 34 of those answers. Most are guessable generic answers ("Email", "Millennials and Gen Z", "IRS standard mileage rates", "Hickory"). About 8 look too generous to me:
   - `dyumxvdh-q3` "68 cents" vs reference 67 cents
   - `emtcglvr-q2`, `dsdycemj-q2`: different content from the reference
   - `aajchomv-q3`, `bgdvjeii-q3`, `creeipvr-q3`, `dkkoibzi-q1`, `emegdlts-q2`: partial overlap only

   That is my reading, not a human annotation. It matters because No-Context sets the floor of every headroom share. The κ validation should look at this anchor in particular.
5. **Test-retest cannot measure judge reliability as configured.** It repeats the identical call (temperature 0, seed 42) and agreed on 150 of 150. The notebook's disattenuation step would then divide by √1.0 and change nothing. A meaningful reliability needs either a second judge or a human second rating.
6. **Faithfulness and relevancy do not discriminate.** On the 162 secondary-sample trials, relevancy is 1.0 in every condition, and faithfulness is 0.93 to 1.0. That includes refusals, which the judge counts as faithful and relevant. As run, these columns cannot tell models apart.
7. **Most questions have one gold chunk, not the documented 1.7.** The sample has 1.21 gold chunks per question (`corpus_info.json`); `spec-v2.md:20` says 1.7. 22% of questions have more than one. So MRR and nDCG differ from Hit mainly through rank, and step 7 suggests rank inside the top 5 does not matter to the generator. That is a plausible reason Hit@5 predicts best, but this trial does not test it.
8. **"Saturation rank r* = 1" here means "not enough data", not "rank 2 is worse".** Rank 2 scores 0.909 against 0.867 for rank 1. But the 90% interval of the difference [−0.008, 0.093] crosses the 0.05 margin, so the code cannot call it equivalent. It then stops and reports 1 (`stats.py:323-328`).
9. **The harness keeps the judge in RAM for 30 minutes after a stage.** `arena/llm.py:65` sends `keep_alive: "30m"`. After judging, Ollama's `llama-server` held 16.9 GB of RAM, which left 2.8 GB free. In that state I also started the truncation probe and the notebook at the same time, against my own one-job-at-a-time rule, and the notebook's kernel died. Running `ollama stop gemma4:12b` between stages avoids it. This may be the "memory pressure" behind the pilot's crashes that `RUNNING-v2.md` mentions (guess).
10. **The main run takes less time than planned.** Generation took 3.5 s per trial, the correctness judge 0.74 s, and the faithfulness/relevancy judge 7.2 s per item (120 items in 14.4 min). For 700 questions × 13 conditions that is about 9 h of generation and about 5 h of judging: 2 h for correctness and about 3 h for the secondary metrics on roughly 1,500 items. `RUNNING-v2.md` estimates 14 h of judging. Given finding 6, `--no-secondary` would save those 3 h. bge-base took 37 min to embed on the CPU.
11. **One sampled question is unanswerable.** `dytzouok-q1` has the reference "The document does not provide the specific name ...". The loader only drops the exact string "The answer is not found in the document." (`datasets.py:15,68`). It is 1 of 700 and falls inside the analysed 150. MiniLM-L12's refusal on it was judged correct, which is right.

## What this trial cannot tell you

- Whether the judge agrees with a human. Label `annotation.csv`, then run `arena agreement`.
- Anything about the other 5 roster models or about MIRAGE.
- Fine differences between models. At 150 questions the intervals are about ±0.07, so only gaps of 0.1 or more show up.

## Reproduce

```powershell
powershell -File docs\research\trial-run\run.ps1               # resumes if interrupted
$env:ARENA_DATA_DIR="data\v2-trial"
jupyter nbconvert --to markdown --execute notebooks\analysis_v2.ipynb --output-dir docs\research\trial-run --output analysis_v2_trial
python docs\research\trial-run\walkthrough.py data\v2-trial repliqa 4 > docs\research\trial-run\walkthrough.md
python docs\research\trial-run\truncation_probe.py repliqa minilm-l12,minilm-l6 > docs\research\trial-run\truncation.md
```
