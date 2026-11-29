# What does the first full HPC run show?

Ran on the HPC cluster from 2026-10-31 to 2026-11-09 (`hpc/run.sh`, tickets 17–20), on branch
`research/trial-run` at commit `bcd9075`. It is the **test run**: the full pipeline with the author's
150 trial-run labels as a provisional label sample (`hpc/use_trial_labels.py`). The main run follows
with the design of 2026-11-06 and the raters' labels, so no number here goes into the thesis text.
Its purpose is to show that the pipeline runs end to end, that every section of chapter 4 can be fed
from its output, and what has to change before the main run.

The data is on the PC in `../hpc-results/arena-data/` (677 MB, without the vector cache). The
executed notebooks, one per dataset and generator, are in `../hpc-results/arena-data/notebooks/`. They
were run on the PC on 2026-11-09 with `hpc/run_notebook.py`, because the cluster's notebook stage
failed (finding 7). Brackets are 95% intervals from resampling queries.

## What ran

| | RepLiQA | MIRAGE |
|---|---|---|
| Queries | 1,400 (150 exploration, 1,250 confirmation) | 1,400 (150, 1,250) |
| Chunks | 15,660 | 36,864 |
| Conditions | 33: 29 embedding models (block 0: 10, block 1: 11, block 2: 8), BM25, Oracle, No-Context, `minilm-l12-512` | same |
| Trials | 138,600 (1,400 × 33 × 3 generators) | 138,600 |
| Verdicts | every trial by all three judges, `judge_status` ok on all | same |

Generators nemotron-3-nano:4b, qwen3.5:9b and granite4.1:30b; judges gemma4:12b (tie-break),
llama3.3:70b and mistral-small3.2:24b; all at temperature 0, seed 42, digests in `manifest.json`.
Every model passed `model_check.json`. The stopping rule asked for block 2 (Δ S₀→S₁: granite 0.023,
nemotron 0.033, qwen 0.031 against 0.03), and block 2 ran.

Two stages failed once on the way and were resubmitted with `run.sh --retry` (`run-state/*.failed-*`):
the block-2 load check and ticket 19. The retries passed without a code change.

## Findings about the data

**1. `slx-v0.1` is all-MiniLM-L6-v2.** Its top-10 lists and scores equal `minilm-l6`'s on every query
of both datasets, its parameter count is the same (22,713,216), and CKA between the two is 1.000. Its
card claims a fine-tune from `nreimers/MiniLM-L6-H384-uncased` but copies all-MiniLM-L6-v2's card. So
block 1 holds 10 distinct models, not 11, and one model would count twice in every all-block analysis.
**Before the main run:** drop it from `config.BLOCK_1` or draw a replacement, and record it.

**2. `gemma-2b-embeddings` is not a retrieval model.** Hit@5 is 0.081 on RepLiQA and 0.044 on MIRAGE;
its answers are worse than No-Context (qwen3.5:9b: 0.106 against 0.263 on RepLiQA) and three in four
are abstentions. It loads as its card prescribes (sentence-transformers, mean pooling, no prompts), and
the card reports four classification tasks and no retrieval training. The number is real. It widens
the Hit@5 range, which the main question wants, but it is an outlier in every model comparison.

**3. The large decoder-based embedders flip between the datasets.** Qwen3-Embedding-4B/8B and
F2LLM-v2-8B reach Hit@5 0.97 on MIRAGE, the best of all, but 0.65–0.66 on RepLiQA, below e5-small
(0.840) and BM25 (0.922). RepLiQA's documents are invented and its questions use their proper nouns,
which favours lexical matching (BM25 is best on RepLiQA and in the lower third on MIRAGE). The prompt
and the 512-token limit are as documented. Not a fault as far as checked, but worth a sentence in 5.1.

**4. The provisional labels fit this run only in part.** qwen3.5:9b's digest changed since the trial
run, and 82 of the 150 labelled answers were reproduced (`labels/PROVISIONAL`). The judges therefore
judged 68 answers that the author had not labelled. The agreement below is a test of the code, not a
result.

## Results, in the order of chapter 4

Every pre-registered analysis below uses **block 0 only** (10 models and BM25), as the frozen code
does. Ticket 22 moves them to all blocks.

### 4.1 The judges

| | value |
|---|---|
| Panel against the author on 120 val items | κ 0.855 [0.751, 0.943], outcome **pass** |
| gemma4:12b / llama3.3:70b / mistral-small3.2:24b alone | κ 0.839 / 0.855 / 0.873 |
| Fleiss κ among the three judges, 277,200 trials | 0.891 |
| Test-retest of gemma4:12b on val | 120 of 120 identical |

All κ, not α (ticket 21), one rater, and only RepLiQA and qwen3.5:9b in the label sample.

### 4.2 Retrieval and accuracy per condition

Accuracy follows Hit@5 closely. Over the 30 retriever conditions the Spearman correlation of mean
Hit@5 with mean accuracy is 0.996 (RepLiQA, qwen3.5:9b). Hit@5 spans 0.08–0.92 on RepLiQA and
0.04–0.97 on MIRAGE, so the wide range the main question needs is there.

| | RepLiQA granite / nemotron / qwen | MIRAGE granite / nemotron / qwen |
|---|---|---|
| Oracle | 0.964 / 0.947 / 0.950 | 0.946 / 0.931 / 0.947 |
| No-Context | 0.311 / 0.308 / 0.263 | 0.239 / 0.100 / 0.154 |
| Best retriever (accuracy) | BM25 0.918 / 0.901 / 0.901 | qwen3-8b 0.859, f2llm 0.812, nomic-v2 0.856 |
| MiniLM-L12 at 128 → 512 tokens, Hit@5 | 0.483 → 0.708 | 0.801 → 0.806 |

No-Context reaches about 30% on RepLiQA, a dataset built to be unseen. Twelve correct No-Context
answers of qwen3.5:9b, drawn at random, show why: the question often gives the answer away ("What
does the 'Silent Streets' project aim to achieve?" → "To reduce traffic noise"), and the judges
accept vague answers that only point the same way ("Energy costs" for "power savings", "They were
excited and supportive" for a startup that offered funding and a platform). So the 30% measures
guessable questions and a lenient judge, not knowledge of the documents. 5.3 has to read the
No-Context check that way, and the raters' labels will show how lenient the judges are. A first check
(2026-11-11, `judge-leniency-check.md`): the author marked 23 of 60 accepted No-Context answers
incorrect.

### 4.3 Main question: does a hit predict a correct answer?

β_W, the within-query risk difference of a hit, on the 1,250 confirmation queries:

| | granite | nemotron | qwen |
|---|---|---|---|
| RepLiQA | 0.813 [0.787, 0.837] | 0.667 [0.636, 0.697] | 0.821 [0.798, 0.844] |
| MIRAGE | 0.723 [0.685, 0.760] | 0.652 [0.613, 0.690] | 0.720 [0.684, 0.757] |

Every interval lies far above 0 and above the SESOI of 0.05. All 1,400 queries and the document
bootstrap on RepLiQA give the same values to two decimals. The replication prediction (β_W smaller on
MIRAGE) is **confirmed** for granite (−0.090 [−0.135, −0.044]) and qwen (−0.101 [−0.146, −0.058]) and
**inconclusive** for nemotron (−0.014 [−0.063, 0.036]).

The prediction holds, but not for the reason the analysis plan gives. It expected the generators to
know more MIRAGE answers, so that a miss costs less there. The opposite is the case: P(correct | miss)
is 0.08–0.10 on MIRAGE against 0.14–0.25 on RepLiQA, and No-Context is lower on MIRAGE too (4.2). β_W
is smaller on MIRAGE because a hit helps less there: a gold chunk at rank 2–5 gives 5–13 points fewer
correct answers than one at rank 1 (4.6), while on RepLiQA the rank hardly matters.

The bridge: with Hit@5 held fixed, the model effects against the best model shrink to about zero;
where the share is reportable, Hit@5 carries 78–101% of a model's effect (RepLiQA, qwen).

### 4.4 Which metric predicts best?

Within-query AUC on the confirmation set:

| | Hit@5 | MRR@5 | nDCG@5 | Recall@5 | Hit@10 |
|---|---|---|---|---|---|
| RepLiQA qwen | 0.910 | 0.911 (equiv.) | 0.914 (equiv.) | 0.915 (better) | 0.781 |
| MIRAGE nemotron | 0.760 | 0.799 (better) | 0.806 (better) | 0.771 (better) | 0.688 |

On MIRAGE the rank-aware metrics beat Hit@5 for every generator; on RepLiQA MRR@5 is equivalent to
Hit@5 for every generator. Recall@5 is "better" everywhere by under 0.012, which is the multi-gold
queries (4.6% on RepLiQA). Hit@10 is far worse everywhere, as expected with k = 5, but the code calls
it "inconclusive" (finding 6). Pooled r of Hit@5 with correctness is 0.808 [0.785, 0.832], within-query
r_rm 0.826 (RepLiQA, qwen).

### 4.5 SQ1: headroom and model contrasts

| | granite | nemotron | qwen |
|---|---|---|---|
| RepLiQA headroom _H_ | 0.654 [0.628, 0.679] | 0.639 [0.613, 0.666] | 0.687 [0.661, 0.713] |
| RepLiQA spread _S_ (best e5-small) | 0.502 | 0.407 | 0.467 |
| RepLiQA gap 1 − _H_best | 0.180 | 0.197 | 0.182 |
| MIRAGE headroom _H_ | 0.706 [0.681, 0.731] | 0.831 [0.811, 0.851] | 0.794 [0.771, 0.816] |
| MIRAGE spread _S_ | 0.147 | 0.119 | 0.131 |
| MIRAGE gap 1 − _H_best | 0.134 | 0.170 | 0.134 |

Every headroom lower bound clears 0.20, so the shares are reportable everywhere. The embedding model
moves accuracy by more than the SESOI in all six. Against the best block-0 model, RepLiQA gives 9 of 9
contrasts *worse* for granite and qwen and 7 worse, 2 equivalent for nemotron; MIRAGE gives 5 worse
and 4 equivalent for each generator. The spread is driven by MiniLM-L12 at 128 tokens; without it the
spread in points would be about 0.12 instead of 0.32 (RepLiQA, qwen; minilm-l12-512 gains 0.208
accuracy).

### 4.6 SQ2: rank of the first gold chunk

The notebook's figures are **wrong** here (finding 5). A fixed-effects estimate of the difference to
rank 1 gives a plausible picture:

| | rank 2 | 3 | 4 | 5 | miss |
|---|---|---|---|---|---|
| RepLiQA qwen | −0.007 | −0.030 | −0.054 | −0.039 | −0.840 |
| MIRAGE qwen | −0.053 | −0.082 | −0.126 | −0.099 | −0.754 |

On RepLiQA accuracy hardly depends on the rank inside the top 5; on MIRAGE it drops by 5–13 points
after rank 1. Point estimates only; the interval and TOST come once `stats.saturation` is fixed.

### 4.7 Robustness

- Kendall's τ-b between the generators' rankings of the block-0 models: 0.911–0.956, every lower bound
  above 0.80, so the generators rank the models alike.
- Size ladders (adjacent steps, Holm): on RepLiQA bge-base beats bge-small and MiniLM-L6 beats
  MiniLM-L12 for every generator, but qwen3-0.6b beats qwen3-4b and qwen3-8b equals qwen3-4b, so
  bigger is not better within Qwen3; on MIRAGE every step is equivalent except bge-large > bge-base for granite.
- CKA against verdict agreement: Spearman ρ 0.76–0.77 per generator (descriptive).

### Claims table

| claim | RepLiQA g / n / q | MIRAGE g / n / q |
|---|---|---|
| Hit@5 predicts correctness | ✓ ✓ ✓ | ✓ ✓ ✓ |
| … above the SESOI | ✓ ✓ ✓ | ✓ ✓ ✓ |
| Headroom shares reportable | ✓ ✓ ✓ | ✓ ✓ ✓ |
| Model moves accuracy > SESOI | ✓ ✓ ✓ | ✓ ✓ ✓ |
| MRR@5 better than Hit@5 | – – – | ✓ ✓ ✓ |
| nDCG@5 better than Hit@5 | ✓ ✓ – | ✓ ✓ ✓ |
| Recall@5 better than Hit@5 | ✓ ✓ ✓ | ✓ ✓ ✓ |
| MRR@5 as good as Hit@5 | ✓ ✓ ✓ | – – – |
| β_W smaller on MIRAGE | ✓ – ✓ (both datasets) | |

## Findings about the code

**5. `stats.saturation` is biased.** It subtracts each query's mean accuracy from every trial and then
averages per rank. The query mean is dominated by the misses, so a query with many misses pushes its
few late hits up. The result is that ranks 2–5 come out *better* than rank 1 (RepLiQA qwen:
+0.050 … +0.108) and the miss effect is halved (−0.456 against −0.840 by fixed effects). The fix is the
within estimator: regress the demeaned outcome on the demeaned rank dummies, as `_fe_ols` already does
for β_W. `stats.py` is frozen, so this is a ticket with a recorded deviation.

**6. `metric_comparison` has no "worse" verdict.** Hit@10's AUC lies 0.07–0.14 below Hit@5's with the
whole interval below, but the verdict reads "inconclusive". Add *worse* as the mirror of *better*.

**7. The notebook crashed on one rater.** §9 read `human_agreement["pairwise_kappa"]`, which
`annotate.human_agreement` leaves out with a single rater. Fixed in the notebook on 2026-11-09 (not
frozen). The cluster's notebook and verify stages of 20-final still have to be rerun after the sync.

**8. The gaps of the chapter-4 map, confirmed on real output.** No MTEB column, no Hit@1/@3 (ticket
22), κ in place of α (ticket 21), no table of claims under the sensitivity analyses, no counts of trials
with a verdict or dropped. The claims table reads only the primary outcome.

## What this means for the main run

1. Drop or replace `slx-v0.1` (finding 1).
2. Fix `stats.saturation` and add *worse* to `metric_comparison` (findings 5 and 6), with tickets 21,
   22 and the missing outputs of finding 8, then move the prereg tag and record the deviation.
3. Make sure the label sample holds enough No-Context answers to measure the judges' leniency (4.2).
4. Draw the real label sample and have the raters label it; their labels replace `labels/`.
