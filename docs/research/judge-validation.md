# How is the system validated, how do the human labels agree with the LLM judge, and why use a judge?

Results from the trial run of 2026-10-08 ([trial-run.md](trial-run.md)), with the 150 human labels added on 2026-10-09. The annotator is the thesis author. [trial-run/judge_agreement.py](trial-run/judge_agreement.py) computes every number in this note, and [trial-run/judge-agreement.md](trial-run/judge-agreement.md) is its output.

**Since 2026-10-31 judge validation uses Krippendorff's α, not Cohen's κ** ([analysis-plan.md](../analysis-plan.md), last section). The κ figures below stay as measured. On the same labels the judge's α is 0.873 [0.773, 0.949] on val and 0.842 over all 150. Exact match drops from κ 0.177 to α −0.022, because it calls 13% of the trials correct where the human calls 61%.

## Question

How do we validate the evaluation system as a whole? How well do the human correctness labels agree with the LLM judge's verdicts? And why does the thesis grade answers with an LLM judge instead of a token metric?

## Answer

- **The system is validated in layers.**
  - The code is covered by tests.
  - The Oracle and No-Context anchors check that the pipeline responds to retrieval at all.
  - The judge is checked against human labels.
  - Only then are its verdicts used to grade embedding models and to test whether retrieval metrics predict answer quality.
- **The judge passes the spec's check.** On the 120 validation trials, Cohen's κ between the human labels and the judge is **0.873** [0.772, 0.949], with 94.2% agreement. That is above the spec's floor of 0.667 and its target of 0.80 (`spec-v2.md` §7). The lower end of the interval clears the floor but not the target. Over all 150 labelled trials κ is 0.842, and the correlation of the two 0/1 labels (phi) is 0.846.
- **The judge leans lenient.** Of 11 disagreements, 9 are answers the judge accepted and the human rejected. The judge finds 97.8% of the answers the human calls correct, but rejects only 84.5% of those the human calls incorrect.
- **At the level of conditions the two agree completely.** Ranked by share of correct answers, the human and the judge order all 7 conditions the same way (Spearman 1.0).
- **Why a judge.** No cheap metric reaches human-level agreement as a correct/incorrect verdict. Exact match reaches κ 0.18 and containment κ 0.23. Token recall, ROUGE-L and semantic similarity sort answers almost as well as the judge (AUC 0.86 to 0.91), but they need a cut-off. A cut-off tuned on the 30 dev trials gives only κ 0.44 to 0.53 on the 120 val trials. The judge needs no cut-off and reaches 0.873.
- **Caveats.**
  - There is one annotator, so there is no human-to-human ceiling.
  - Judge test-retest is uninformative as configured.
  - On my reading, about half of the 11 disagreements are labelling questions rather than judge errors (see the last section).

## How the whole system is validated

Each layer has to hold before the next one means anything.

| layer | question | how | result in the trial |
|---|---|---|---|
| 1. Code | Does each stage compute what the spec says? | 51 tests on synthetic data with a fake LLM (`tests/`) | 51 passed |
| 2. Pipeline sanity | Does answer quality react to retrieval at all? | Oracle (gold chunks) vs No-Context (no chunks) | judge-correct 0.960 vs 0.227; headroom 0.733 [0.660, 0.807] |
| 3. Outcome validity | Does the judge's "correct" mean what a human means? | 150 blind human labels, Cohen's κ on 120 untouched val trials | κ 0.873, passes (this note) |
| 4. Judge stability | Does the judge give the same verdict twice? | judge re-scores the 150 labelled trials | 150 of 150 identical; uninformative at temperature 0 and a fixed seed ([trial-run.md](trial-run.md) finding 5) |
| 5. Retrieval to answer | Do retrieval metrics predict correctness? | pooled and within-question correlations | Hit@5 r = 0.825; P(correct \| hit) 0.94 vs P(correct \| miss) 0.08 |
| 6. Model comparison | Is model A better than model B? | paired permutation test, Holm correction, smallest effect 0.05 | see [trial-run.md](trial-run.md) step 5 |

Layers 5 and 6 are the thesis results. They are only as good as layer 3, because every headroom share, model comparison and correlation is computed from the judge's verdicts.

## How the human labels were collected

- **Sample.** `python -m arena annotate --make` drew 30 dev and 120 val trials. It takes at most one trial per question in each set and goes round-robin across the 7 conditions, so each condition has 21 to 23 trials. The order is shuffled (`arena/annotate.py:21-48`).
- **Blinding.** The sheet shows the question, the reference answer and the generated answer. It does not show the condition or the judge's verdict, which sit in `annotation_key.csv`.
- **Rule.** "Correct = states its essential information" of the reference answer (`docs/RUNNING-v2.md:74`). The judge prompt says the same and adds "even if it is worded differently, shorter, or longer" (`arena/prompts.py:23-30`).
- **Roles of the two sets.** Dev may be used to revise the judge prompt once. Val decides whether the judge passes and must not be used for tuning (`spec-v2.md` §7).

## How the human labels agree with the judge

### Trial by trial

| set | n | Cohen's κ [95% CI] | agreement | phi |
|---|---|---|---|---|
| val | 120 | **0.873** [0.772, 0.949] | 0.942 | 0.874 |
| dev | 30 | 0.727 [0.462, 0.933] | 0.867 | 0.756 |
| all | 150 | 0.842 [0.744, 0.926] | 0.927 | 0.846 |

| all 150 | judge correct | judge incorrect |
|---|---|---|
| human correct | 90 | 2 |
| human incorrect | 9 | 49 |

Cohen's κ is the agreement left after removing what two raters would reach by chance, given how often each says "correct". The human marked 61.3% of the trials correct, and the judge 66.0%. On the Landis and Koch scale, values above 0.80 count as "almost perfect" agreement. Phi is the plain Pearson correlation of the two 0/1 labels, and it gives the same picture.

**Comparison with published judges.** On binary, reference-guided short-answer QA, judges of 7 to 14B parameters reach Scott's π of about 0.67 to 0.78, against 0.96 between humans (Thakur et al., via [judging.md](judging.md)). Scott's π and Cohen's κ are close relatives. Our κ of 0.873 is at the upper end of that range or above it. RepLiQA's short reference answers make grading easier than open-ended QA, which is a likely reason (inference).

### Condition by condition

| condition | n | human correct | judge correct | judge minus human | agreement |
|---|---|---|---|---|---|
| oracle | 21 | 1.000 | 1.000 | 0.000 | 1.000 |
| bm25 | 21 | 0.857 | 0.952 | +0.095 | 0.905 |
| bge-base | 23 | 0.826 | 0.826 | 0.000 | 0.913 |
| bge-small | 22 | 0.682 | 0.773 | +0.091 | 0.909 |
| minilm-l6 | 21 | 0.524 | 0.667 | +0.143 | 0.857 |
| minilm-l12 | 21 | 0.286 | 0.333 | +0.048 | 0.952 |
| no_context | 21 | 0.095 | 0.048 | −0.048 | 0.952 |

The two raters rank the conditions identically (Spearman 1.0 over 7 conditions). The judge is slightly more generous than the human for the retrievers and slightly stricter for No-Context. With about 21 trials per condition these offsets are noisy: one trial is 0.048. The main run should check them again on the full roster.

## Why an LLM judge

### The primary outcome has to be correctness against a reference

The thesis asks how retrieval affects the *answer*, so the outcome must say whether the answer is right. Context-based measures cannot do that for every condition. Faithfulness is undefined for No-Context, which has no context, and RAGAS even scores an answer with no claims as perfectly factual ([judging.md](judging.md)). The outcome therefore compares the answer with the reference answer. The open choice is who makes that comparison.

### The cheap metrics, tested on the same 150 labels

| score | AUC against human [95% CI] | as a verdict: val κ with a cut-off tuned on dev | val κ with the best possible cut-off (optimistic) |
|---|---|---|---|
| **LLM judge** | **0.912** [0.858, 0.958] | **0.873** (no cut-off needed) | 0.873 |
| ROUGE-L | 0.911 [0.860, 0.953] | 0.436 (cut-off 0.667) | 0.761 (cut-off 0.276) |
| token recall | 0.889 [0.832, 0.936] | 0.444 (cut-off 0.636) | 0.674 (cut-off 0.357) |
| semantic similarity | 0.856 [0.788, 0.914] | 0.531 (cut-off 0.655) | 0.606 (cut-off 0.546) |
| containment | 0.641 [0.598, 0.688] | κ 0.234 (already 0/1) | |
| exact match | 0.609 [0.568, 0.653] | κ 0.177 (already 0/1) | |

AUC is the chance that a human-correct answer scores higher than a human-incorrect one. By that measure, ROUGE-L sorts answers as well as the judge. But a sorted list is not a verdict. To say "correct" or "incorrect", ROUGE-L needs a cut-off, and the best cut-off on dev (0.667) is far from the best on val (0.276). Answers here range from "30%" to long sentences, so word overlap has no stable meaning across questions. The judge reaches 0.873 with no tuning at all. Even the best cut-off chosen on the val set itself, which is cheating, leaves every token metric below the judge.

Exact match and containment fail for a different reason. They never accept a wrong answer here, but they reject most correct ones. Of the 92 answers the human calls correct, containment accepts 28% and exact match 22%; the rest are paraphrases.

### What the judge buys, and what it costs

- **It buys** one binary verdict per trial that matches a human at κ 0.87. That verdict feeds the headroom shares, the paired model comparisons and the predictive-validity correlations directly.
- **It costs** about 0.74 s per verdict on the RX 6700 XT. That is about 2 h for the main run.
- **Risks**, and how the harness limits them:
  - **Self-preference.** The judge (gemma4:12b) comes from a different model family than the generator (qwen3.5:9b), enforced in `arena/llm.py:31-38`.
  - **Knowing the condition.** The judge never sees which retriever produced the context, or the context itself (`arena/prompts.py:35`).
  - **Scale drift.** The verdict is binary, at temperature 0, with a fixed seed and a JSON schema (`arena/judge.py:54`).
  - **Leniency.** This one remains, and the validation above measures it.
- **What stays cheap.** Exact match, containment, token recall, ROUGE-L and semantic similarity are still stored for every trial. The notebook uses them as sensitivity outcomes. Token recall, ROUGE-L and semantic similarity order the conditions almost as the judge does ([trial-run.md](trial-run.md) step 3). That is a second, independent check on the judge.

## The 11 disagreements

The "my reading" column is my own judgment against the labelling rule in `RUNNING-v2.md:74`. It is not a second annotation.

| item | set | condition | in short | human | judge | my reading |
|---|---|---|---|---|---|---|
| 6 | val | minilm-l6 | lists different activities than the reference | incorrect | correct | judge too lenient |
| 42 | val | minilm-l6 | "carved figurine no larger than a hand", reference "figurine of a wyvern" | incorrect | correct | judge too lenient |
| 144 | val | bge-base | hardware part right, "energy costs" instead of capex to opex | incorrect | correct | borderline |
| 9 | dev | minilm-l6 | hardware part right, "pay-as-you-go" for capex to opex | incorrect | correct | borderline |
| 80 | dev | bm25 | "October 1, 2024" where the reference says only October 2024 | incorrect | correct | borderline (invented day) |
| 8 | val | bge-small | contains the whole reference plus more details | incorrect | correct | correct under the rule |
| 13 | val | bm25 | contains both parts of the reference plus more | incorrect | correct | correct under the rule |
| 60 | dev | bge-small | collection drives and partnerships, as in the reference | incorrect | correct | correct under the rule |
| 98 | dev | minilm-l12 | "30%" for "30% decrease" | incorrect | correct | correct under the rule |
| 93 | val | no_context | different app features than the reference | correct | incorrect | judge right |
| 131 | val | bge-base | names the wrong person as initiator | correct | incorrect | judge right |

So the judge is clearly too lenient on 2 items: it accepts a partial or different answer. 3 items are borderline. In 6, the human label departs from the written rule. In 4 of those (8, 13, 60, 98) the human was stricter: perhaps extra details counted against an answer, or the reference's wording was expected. In 2 (93, 131) the human accepted an answer that contradicts the reference.

**What follows from this.**

- **The judge prompt does not need a revision.** The 4 dev disagreements are the only ones the spec allows for tuning, and on my reading none of them is a clear judge error.
- **Write the labelling rule down precisely.** In particular, decide whether extra or invented details make an answer incorrect, then re-check items 8, 13, 60, 93, 98 and 131 against it. If val items 8, 13, 93 and 131 followed my reading, val κ would be 0.945. That figure only shows the direction; it is not a result.
- **The leniency is real but small.** It shows on partial answers (items 6, 42, maybe 144). It raises the weaker retrievers' correctness by a few points, so report it as a limitation next to κ.

## What this validation does not cover

- **A human-to-human ceiling.** With one annotator there is none. A second person labelling about 50 of the val items would give one, and judge papers compare against that ceiling rather than a fixed cut-off ([judging.md](judging.md)).
- **The full roster.** The sample covers 5 of the 10 embedding models.
- **MIRAGE.** Its answers are shorter and its questions are Wikipedia facts, so the judge may behave differently there.
- **Judge reliability.** Test-retest at temperature 0 repeats the identical call, so it cannot measure reliability.

## Reproduce

```powershell
$env:ARENA_DATA_DIR = "data\v2-trial"
python -m arena agreement --dataset repliqa             # kappa, CI, confusion, test-retest (spec §7)
python docs\research\trial-run\judge_agreement.py data\v2-trial repliqa > docs\research\trial-run\judge-agreement.md
```
