# Analysis plan, frozen before the confirmation queries are scored

Status: **frozen.** The git tag `prereg-analysis` marks the commit that holds this note and the
analysis code; `git show prereg-analysis` gives its hash and date.

This note lists every choice fixed before any confirmation query gets a verdict (spec amendments
§9 step 5, review board pre-run steps 3 and 9). It collects choices made elsewhere, plus four decided on 2026-10-18
(last section).
Each line names where the choice is argued and where the code implements it. Terms follow
[CONTEXT.md](../CONTEXT.md).

## What the freeze covers

- **Frozen code.** `arena/config.py`, `datasets.py`, `metrics.py`, `score.py`, `stats.py`,
  `geometry.py`, `judge.py` and `annotate.py`, as `arena/prereg.py` lists them.
- **The guard.** `judge` refuses to give verdicts on confirmation queries, and `score` refuses to
  score them, unless the tag is an ancestor of HEAD and every frozen file matches the tag.
  `judge --set exploration` runs without the tag.
- **Not frozen.** `arena/prompts.py`, because §1.3 allows one revision of the judge prompt after
  validation. Also not frozen: transport and pipeline code (`llm.py`, `generate.py`,
  `retrieve.py`, `cli.py`), so they can be fixed on the HPC.
- **Deviations.** Any later change to a frozen file needs a new decision. The thesis appendix
  lists it with its reason and date (board analysis plan, point 10).

## 1. Queries

- 1,000 queries per dataset (1,400 until the decision of 2026-11-06 on queries and judge order).
  The first 700 are drawn with seed 0. The other 300 are drawn with seed 1 from the answerable
  queries outside them, and are the first 300 of the earlier 700-query draw. On RepLiQA they only come from documents no
  exploration query uses (spec amendments §7.1; `datasets.extend_sample`).
- **Exploration set:** the 150 trial-run queries, marked by the `exploration` flag in
  `queries.jsonl`, not by qid order. The gold rule, the estimands and the contrast family were
  developed on them.
- **Confirmation set:** the other 850 queries. The main question and the metric comparison are
  answered on them. Estimates over all 1,000 are secondary (`*_all`).
- The model comparison (sub-question 1) and the headroom use all 1,000 queries (board).
- The 150 labelled trials come from the exploration set only (§3.2), so labelling reveals nothing
  about the confirmation set.

## 2. Conditions

- **Block 0, the pre-registered roster:** minilm-l6, minilm-l12, mpnet, e5-small, gte-small,
  bge-small, bge-base, nomic, bge-large and qwen3-0.6b (gte-base if qwen3-0.6b fails, spec.md §2).
  Then BM25, Oracle and No-Context.
- **Native lengths.** Each embedding model runs at its own maximum input length, capped at 512
  tokens (`config.MAX_SEQ_LENGTH`, board step 2). Each run records its real `max_seq_length`.
- **Sensitivity condition:** `minilm-l12-512`, MiniLM-L12 forced to 512 tokens (board step 3). It
  enters no confirmatory analysis and no correlation set. `stats.sensitivity` reports it in one
  line next to minilm-l12.
- **Block 1:** Qwen3-Embedding-4B and 8B, then the 9 models `draw.py` drew (spec amendments §4.1,
  `config.BLOCK_1`). `slx-v0.1` was replaced by the next draw in its cell (decision of 2026-11-10).
- **Block 2:** the 8 models drawn on 2026-10-30 (`config.BLOCK_2`). It always runs (decision of
  2026-11-06).
- **Every pre-registered analysis uses all three blocks** (decision of 2026-11-06, which replaces
  "every pre-registered analysis stays on block 0"; ticket 22 changes `stats._retriever_trials`).
  With all 29 models loaded that is 30 retriever conditions: the embedding models of blocks 0–2
  and BM25. Oracle and No-Context enter only the headroom (spec §9). `minilm-l12-512` stays out.

## 3. Outcome

- **Outcome:** the panel verdict, correct or incorrect against the reference answer
  (`judge_correct`). Token recall and ROUGE-L are sensitivity outcomes.
- **Panel rule** (§1.1; `judge.panel_verdict`): gemma4:12b, llama3.3:70b and mistral-small3.2:24b
  with the same prompt at temperature 0. The majority of the valid votes decides. When two valid
  votes disagree, gemma4:12b's vote decides if it is one of them. A trial with fewer valid votes
  has no verdict and drops out. On confirmation queries llama3.3:70b is asked only where the other
  two disagree or one vote is invalid, which leaves every panel verdict as the full panel's (decision
  of 2026-11-06 on queries and judge order).
- **Agreement statistic:** Krippendorff's α for nominal data, for every agreement figure below
  (changed from Cohen's κ on 2026-10-31; see the last section).
- **Validation path** (§1.3; `annotate.agreement`, `annotate.outcome`):
  1. The panel must reach α ≥ 0.667 against the human majority on the 120 val items.
  2. If it fails, gemma4:12b alone becomes the outcome if it reaches α ≥ 0.667 on the same items.
     It is named in advance, not picked as the judge that scores best.
  3. If gemma4:12b fails too, the judge prompt is revised once on the 30 dev items and the panel
     is validated once more on the val items. The thesis reports both rounds. If that fails as
     well, the run stops for a new decision.
- **Per generator,** the panel's α on that generator's 40 val items is reported. A caveat attaches
  to that generator's conclusions only if the whole 95% CI lies below 0.667
  (`annotate.caveat`).
- **Per kind of trial** (decision of 2026-11-12): the same for the No-Context, Oracle and retriever
  val items apart (`by_kind`). A caveat on No-Context attaches to every headroom share.
- **Also reported:** α among the three judges over every main-run trial. Also gemma4:12b
  alone as a sensitivity outcome. The pilot α of 0.873 is reported as the pilot result only.
- **No correction of verdicts by the human labels** (decision 3 below). The labels validate the
  judges; they do not adjust their scores.

## 4. Relevance label

- **Gold rule** (board step 8; `datasets.gold_by_containment`): a gold chunk is an annotated chunk
  that holds at least half of the reference answer's content words (θ = 0.5). If no chunk
  reaches θ, the single best chunk is gold, the earliest on a tie.
- **Sensitivity:** θ = 0.6 (`gold_t06`), and the dataset's original annotation
  (`gold_annotated`).
- MIRAGE additionally reports retriever positives by answer containment
  (`score.add_containment_relevance`) as a sensitivity label.

## 5. Main question: do retrieval metrics predict answer quality?

Confirmatory, on the confirmation set, per dataset and per generator (`stats.pre_registered`).
Resampling unit is the query: cluster bootstrap with 5,000 draws, percentile intervals, seed
`config.ANALYSIS_SEED`. On RepLiQA a bootstrap over documents is the robustness row.

- **(a) Risk difference** β_W = P(correct | Hit@5) − P(correct | miss) within the same query: a
  linear probability model with query fixed effects over the retriever conditions of blocks 0–2
  and BM25 (`stats.risk_difference`).
- **(b) Bridge.** Each embedding model's effect on correctness against the best one, total and with
  Hit@5 held fixed. The share that runs through Hit@5 is reported only where the total effect is
  at least 4 bootstrap SEs (Freedman et al. 1992). It is not a causal mediation claim
  (`stats.bridge`).
- **(c) Metric comparison.** Within-query AUC of Hit@1, Hit@3, Hit@5, Hit@10, MRR@5, nDCG@5 and
  Recall@5 (Hit@1 and Hit@3 added on 2026-11-06).
  Each other metric is contrasted with Hit@5 by name, with a paired bootstrap 95% CI of the AUC
  difference (`stats.metric_comparison`).
- **Reading rule for (c):** a metric is *better* than Hit@5 if the 95% CI of its AUC difference
  lies wholly above 0, and *worse* if it lies wholly below 0 (added 2026-11-16). It is *equivalent*
  if the CI lies wholly within ±0.02. Otherwise it is *inconclusive*.
- **Reading rule for (a):** Hit@5 *predicts* correctness within a query if the 95% CI of β_W lies
  wholly above 0. The effect is *practically relevant* if the lower bound is at least the SESOI of
  0.05. The reading table on r_rm in evaluation-design §5.1 is reported as a descriptive reading.
- **(d) Replication prediction:** β_W(MIRAGE) < β_W(RepLiQA), because the generators answer more
  of MIRAGE without context. The datasets are independent samples, so each is resampled on its
  own and the CI is that of the difference of the draws. *Confirmed* if the 95% CI of
  MIRAGE − RepLiQA lies below 0, *contradicted* if above 0, otherwise *inconclusive*
  (`stats.replication`). P(correct | miss) is reported per dataset next to No-Context.
- **(e) Mechanism behind (d)**, descriptive, added after the test run (decision of 2026-11-10).
  Per dataset and generator on the confirmation queries: No-Context and Oracle correctness,
  P(correct | Hit@5) and P(correct | miss) over the retriever trials, and each rank's difference
  to rank 1 from `stats.saturation`. The reason (d) gives is supported if P(correct | miss) and
  No-Context are higher on MIRAGE than on RepLiQA. If P(correct | Hit@5) is lower on MIRAGE
  instead, a hit helps less there, and the rank differences show how much of that comes from gold
  chunks below rank 1 (notebook §11).
- **Descriptive:** the pooled, within-query and between-query associations of
  `stats.predictive_validity` (Pearson r, Kendall τ-b, rmcorr, within/between slopes, R², ICC).
  Also the share of queries whose metric varies across conditions. Metrics are not ranked by ΔR².

## 6. Sub-question 1: how much of the headroom does the choice of embedding model decide?

Confirmatory, on all 1,000 queries, per dataset and per generator.

- **Headroom first** (§2.3; `stats.headroom`): headroom = Oracle − No-Context.
  - If its 95% CI lower bound is at least 0.20, the headroom shares and their spread
    S = H_best − H_worst are reported, over every embedding model of blocks 0–2 (the pooled
    estimate, which answers the sub-question). Best and worst are re-chosen in every resample.
  - Below 0.20, shares and S are not reported as results. The sub-question is then answered in
    correctness points, Q_best − Q_worst. It is below the SESOI if its 90% CI is, above it if
    its 95% CI is, and inconclusive otherwise.
- **Per block, the consistency check** (decision of 2026-11-06). The headroom is the same for every
  block, so only best and worst change. For each block on its own: S (or Q_best − Q_worst below
  0.20) and the standard deviation of its models' correctness, which depends less on the number of
  models than S does. The blocks *agree* if each block's S lies inside the 95% CI of the pooled S
  (below 0.20, the same on the points scale). Any other pattern across the blocks is exploratory.
- **SESOI 0.05** on the 0–1 correctness scale (`stats.SESOI`).
- **Contrast family:** every embedding model of blocks 0–2 against the one with the highest
  observed correctness on the same queries, 28 contrasts if all 29 models load (`stats.vs_best`).
  The test is a paired sign-flip randomization test with 10,000 permutations. Holm (α = 0.05) runs
  within each generator's family.
- **Verdicts:** *worse* if Holm p < 0.05. *Equivalent* if the 90% CI lies within ±0.05 (TOST).
  Otherwise *inconclusive*. The contrasts are also reported on the confirmation set alone.
- All pairwise comparisons, 406 with 29 models (`stats.pair_matrix`, `stats.pairwise`), are
  descriptive only.
- **Per dataset.** Raw values are not averaged across datasets. A model counts as better overall
  only if both datasets show the same sign (evaluation-design §4.2).

## 7. Sub-question 2: where does answer quality stop improving?

Exploratory (`stats.saturation`): query-adjusted correctness per rank of the first gold chunk
(1–5, miss), the isotonic curve, and the 90% CI of each level's difference to rank 1 (TOST at
SESOI 0.05). No single saturation level is declared. The differences to rank 1 are within-query
(fixed-effects) estimates (decision of 2026-11-10).

## 8. Three generators

All from §2.3, decided 2026-10-16.

- Every analysis of sections 5–7 runs per generator on that generator's rows only. Holm stays
  within each generator's family.
- **Every claim must hold for each generator separately** (an intersection–union test, Berger
  1982), so no correction across generators is added. Where a claim fails for a generator, the
  thesis names it (`stats.claims_table`).
- **Across generators, one check:** Kendall's τ-b between each pair of generators' rankings of
  the embedding models of blocks 0–2 by correctness, with a shared query-bootstrap CI. The generators rank the
  models alike if every pairwise lower bound lies above 0 (`stats.ranking_agreement`).
- The generator's own effect on correctness is not estimated.

## 9. Stability across blocks, size and embedding spaces

- **Stability check** (§4.3; `stats.stopping_rule`), reported, no longer a gate (decision of
  2026-11-06):
  - S is the rmcorr of Hit@5 with the verdict on RepLiQA, per generator, over every retriever
    condition so far. S₀ uses block 0, S₁ blocks 0–1, S₂ blocks 0–2.
  - A block leaves the result *stable* if, for every generator, its S differs from the one before
    by less than 0.03 and the half-width of its 95% CI is below 0.05.
  - In principle, blocks are added until one leaves the result stable. This thesis runs all three
    blocks and stops after block 2 whatever the check says. If S₂ is not stable, the thesis says
    the result has not settled.
- **Size** (§5; `stats.size_ladders`, `stats.size_scatter`): three ladders, bge-en-v1.5,
  all-MiniLM and Qwen3-Embedding, ordered by MTEB `n_parameters`. Adjacent steps get the paired
  test at SESOI 0.05, with Holm over the steps of each generator and dataset. One scatter of
  every model is descriptive. The MiniLM step mixes size with input length, and the thesis says
  so.
- **Embedding spaces** (§6.1; `arena/geometry.py`):
  - Linear CKA between every pair of models on 5,000 RepLiQA chunks drawn with
    `config.ANALYSIS_SEED`.
  - Next to it, the mean top-5 Jaccard overlap and the verdict agreement per generator.
  - Spearman's ρ between CKA and verdict agreement, marked descriptive.

## 10. Sensitivity and exploratory analyses

These are labelled as such in the thesis:

- the sensitivity condition `minilm-l12-512`
- sub-question 1 with `minilm-l12-512` in place of `minilm-l12`: S, or Q_best − Q_worst below
  0.20, pooled and in block 0 (decision of 2026-11-10)
- θ = 0.6 and the original annotation
- token recall and ROUGE-L as outcomes
- the leniency check of sub-question 1: the headroom, the shares and S with token recall (both
  datasets) and containment (MIRAGE) as outcome (decision of 2026-11-11)
- gemma4:12b alone
- correction for judge unreliability (`stats.disattenuate`, reliability from the test-retest)
- condition-level correlations over the retriever conditions (n = 30 with all models, ecological)
  and the comparison with MTEB ranks
- the main question and the metric comparison on block 0 alone, the scope before 2026-11-06

## Decisions taken 2026-10-18

David decided these before the tag, on points the earlier plans left open or contradicted.

1. **Reading rule of β_W** (section 5). The board plan fixed the estimand but no reading rule;
   evaluation-design §5.1 proposed one on r_rm instead. β_W is read against 0 and the SESOI, and
   the r_rm table becomes descriptive.
2. **The MIRAGE replication prediction stays** (section 5, (d)), as the board analysis plan,
   point 8, proposed. `stats.replication` was added for it before the tag.
3. **No PPI correction of the verdicts.** The board analysis plan, point 7, planned
   prediction-powered inference (Angelopoulos et al., 2023) from extra No-Context labels. Spec
   amendments §3.2 dropped those labels, and the remaining 150 leave about 3 per condition and
   generator. The trial run's rule of thumb is 20 per condition (llm-judge-methodology.md), from
   about 21 labels per condition whose correction still ranged from −0.05 to +0.14. Per-condition
   correction runs per generator and dataset: 13 conditions × 3 generators × 2 datasets = 78 cells,
   so 20 labels each come to about 1,560 labels. Even then the correction's 95% CI is about ±0.12
   (computed from the trial run's 7% judge–human disagreement), wider than the SESOI. Reaching
   ±0.05 needs about 110 labels per cell, about 8,700 in total (computed). The thesis states as a
   limitation that the judges are validated, not corrected. The trial run's PPI result, which kept
   the order of the conditions apart from one tie, is reported as a pilot finding.
4. **θ sensitivity at 0.6** (section 4). The board analysis plan named θ = 0.3 and 0.7; ticket 05
   implemented 0.6, which stays.

## Decision taken 2026-10-30: block 2 drawn before the confirmation set

Block 2 had no place the guard allowed: its models must be in the frozen `config.py`, and adding them
after the stopping rule would move the tag after confirmation verdicts exist (practice report Q1).
David decided to draw block 2 now, before ticket 19 gives any confirmation verdict, and to move the
tag `prereg-analysis` from `c303506` to the commit that adds it. This is a deviation from the frozen code and is
listed as one in the appendix. It changes no analysis: `stats.py` is untouched, block 2 still runs
only if the stopping rule says so, and it enters `trials.parquet` (block 2) and the embedding-space
figures, as before.

- **The draw** (`draw.py`, step 5): the same seeded walk once more over the models block 1 left, one
  model per cell, no model sharing a base with either block. Block 1 is unchanged.
- **8 models, not 9.** The cell T3 < 100M held one eligible model, which block 1 took.
- **Load failures, each replaced by the next draw in its cell** (`load-failures.tsv`):
  `DeepPavlov/rubert-base-cased` and `GritLM/GritLM-7B` ship no sentence-transformers config, and
  `GeoGPT-Research-Project/GeoEmbedding`'s remote code fails under the pinned transformers
  (`'MistralDualModel' object has no attribute '_update_causal_mask'`, HPC load check
  2026-10-31). Their cells now hold `bigscience/sgpt-bloom-7b1-msmarco` and
  `codefuse-ai/F2LLM-v2-8B`. The tag moved a second time for this, still before any confirmation
  verdict.
- **Close relatives, kept by the rule as written.** `sentence_croissant_alpha_v0.2` is an earlier
  version of block 1's v0.4 but has another `adapted_from` base, and `nomic-embed-text-v2-moe` is a
  later version of the roster's nomic v1.5. The series rule of §4.1 covers only other sizes, earlier
  versions and pre-training stages of a roster model, so both stay.
- **Prompts and revisions** as for block 1: MTEB's loader or the model's own sentence-transformers
  config, at main on 2026-10-30. `hpc/submit.sh block2-check` proves each loads offline on the HPC.

## Decision taken 2026-10-31: Krippendorff's α replaces Cohen's κ in judge validation

David decided that every agreement figure of section 3 is Krippendorff's α for nominal data, and
that the pass mark is α ≥ 0.667. The rule is otherwise unchanged.

- **Why.** The 0.667 comes from Krippendorff, who states it for α only. In "Recommendations" (iii)
  of [Krippendorff (2004), *Human Communication Research* 30(3), 411–433](https://doi.org/10.1111/j.1468-2958.2004.tb00738.x)
  he writes: "I suggested elsewhere to require α ≥ .800, and where tentative conclusions are still
  acceptable, α ≥ .667 (Krippendorff, 2004, p. 241)". The "elsewhere" is his book *Content
  Analysis* (2nd ed., 2004), p. 241. Endnote 14 adds: "These standards were suggested for α, and
  the experiments that led to them concerned α only. Other coefficients may require different
  standards." Recommendation (ii) rejects Cohen's κ as "incompatible with reliability concerns in
  content analysis". A κ pass mark therefore had no source for its number. Read in the author's
  manuscript on the [Penn repository](https://repository.upenn.edu/handle/20.500.14332/1886), p. 12
  and endnote 14 on p. 15; it does not show the journal's page numbers.
- **What changes.** The panel and each judge against the human majority, with query-bootstrap
  CIs. The per-generator and per-dataset figures with their caveat rule. Agreement among the
  raters: α over all raters replaces Fleiss' κ, and the mean pairwise α replaces the mean pairwise
  Cohen's κ. The mean α of the panel with each single rater. Agreement among the three judges over
  every trial: α replaces Fleiss' κ.
- **What it does to the numbers.** α and κ differ only when the two sides call "correct" at
  different rates. On the pilot's 120 val trials, gemma4:12b's α equals its κ: 0.873, 95% CI
  [0.773, 0.949], against κ's [0.772, 0.949]. Over all 150 pilot trials both are 0.842. This was
  computed on 2026-10-31 by a one-off script that uses `annotate.kappa_ci`'s query bootstrap (seed 0,
  5,000 draws) and reproduces κ exactly. Across every possible 2 × 2 table of 120 items with
  κ ≥ 0.667, α is at most 0.008 lower (enumerated). Exact match is the exception. It calls 13% of
  the 150 pilot trials correct where the human calls 61%, so its κ of 0.177 becomes α = −0.022.
- **Why now.** No human label of the main run exists yet (ticket 18), so nobody has seen an
  agreement value that this choice could be fitted to.
- **The code follows in ticket 21.** `annotate.py` is frozen and still computes κ. Ticket 21
  changes it and moves the tag `prereg-analysis` a third time, before ticket 18 computes any
  agreement and before any confirmation verdict. This is a deviation from the frozen code and is
  listed as one in the appendix.
- **What 0.667 does not show.** Krippendorff set it for human coders in content analysis, writes
  that "there are no magical numbers", and allows only "tentative conclusions" between 0.667 and
  0.800. No study of LLM judges found so far tests 0.667 as the point from which a judge may
  replace human labels. [Calderon et al. (ACL 2025)](https://arxiv.org/abs/2501.10970) note that for
  such a pass mark "there is no universal standard".

## Decision taken 2026-11-06: every block always runs and enters every analysis

David decided that blocks 1 and 2 always run, and that the main question, the metric comparison
and sub-question 1 use the embedding models of all three blocks. This replaces "every
pre-registered analysis stays on block 0" (section 2; spec amendments §4.4).

- **Why.** The blocks follow the supervisor's suggestion of 2026-10-13: start with 10 models, add
  about 10 at a time from MTEB, and stop when the results stop changing
  ([research/professor-feedback.md](research/professor-feedback.md), item 4). Their purpose is to
  answer the questions on more models than the ten chosen by hand, which the block-0 scope left
  out. Block 0 was a choice made on 2026-10-16, not a constraint.
- **Optional stopping.** Every block runs whatever the data show, so no block's inclusion depends
  on a result. The stopping rule becomes a reported stability check (section 9). In principle
  blocks are added until a new block leaves the result stable; this thesis caps the run at block 2.
- **Sub-question 1.** The pooled S over all blocks answers it. S per block, with the standard
  deviation of the models' correctness, is the consistency check of section 6. S grows with the
  number of models and with weak ones such as models built for other languages, and the thesis says
  so when it reports S.
- **What it costs.** The contrast family grows from 9 to 28, so Holm is stricter and more contrasts
  may end inconclusive. Block 2 adds 67,200 trials and 201,600 verdicts (spec amendments §7.2). The
  human labels cover block-0 conditions only; the judge never sees the condition, so the
  validation is assumed to carry over (inference), and the thesis states it as a limitation.
- **The code follows in ticket 22.** `stats.py` is frozen. Ticket 22 changes it and moves the tag
  `prereg-analysis` a fourth time, before any confirmation verdict (ticket 19). This is a deviation
  from the frozen code and is listed as one in the appendix. The block-0 scope is reported as a
  sensitivity analysis (section 10).
- **Why now.** No confirmation query has a verdict yet, and tickets 17 to 20 are still open, so no
  block 1 or block 2 trial has been judged. Nobody has seen a result this choice could be fitted to.

## Decision taken 2026-11-06: Hit@1 and Hit@3 join the metric comparison

David decided that the metric comparison of section 5 (c) contrasts Hit@1 and Hit@3 with Hit@5, by
the same within-query AUC and the same reading rule as the other metrics.

- **Why.** Chapter 1 of the thesis compares Hit at 1, 3, 5 and 10. Hit@1 and Hit@3 ask whether a
  gold chunk sits near the top of the five the generator reads, which links the metric comparison
  to sub-question 2. Without this decision the thesis would have to call them exploratory.
- **What changes.** `config.CUTOFFS` becomes (1, 3, 5, 10), so scoring adds hit@1 and hit@3 (and,
  as a side effect, MRR, nDCG and Recall at 1 and 3, which no analysis uses). `stats.METRICS` adds
  hit@1 and hit@3. Hit@5 stays the reference metric of (a), (b) and the stability check.
- **What it costs.** Two more contrasts in (c). Each is read on its own interval, as before, with
  no correction across metrics.
- **The code follows in ticket 22.** `config.py` and `stats.py` are frozen, so the change moves the
  tag together with the block decision above, before any confirmation verdict. It is listed as a
  deviation in the appendix.
- **Why now.** No confirmation query has a verdict yet, so no metric comparison has been seen.

## Decision taken 2026-11-10: sub-question 2 by the within (fixed-effects) estimator

`stats.saturation` estimates each rank's difference to rank 1 by OLS on within-query demeaned
correctness and rank dummies (rank 1 the reference), as β_W is estimated in section 5. It replaces
the estimator that subtracted each query's mean correctness and averaged per rank.

- **Why.** The old estimator is biased when misses cluster in some queries. Such a query has a low
  mean, so its few late hits are pushed up. On the test run (exploration queries, 2026-11-09) it put
  ranks 2–5 above rank 1 (RepLiQA, qwen: +0.050 to +0.108) and halved the miss effect (−0.456
  against −0.840). A synthetic set with known rank effects shows the same bias, and the new
  estimator recovers the effects (`tests/test_stats_judge.py`).
- **What stays.** The query cluster bootstrap, now the same resampling as for β_W; the 95% CI of
  each level; the 90% CI of its difference to rank 1 and the TOST at SESOI 0.05; the isotonic
  curve, fitted to the fixed-effects levels weighted by trial count; the output columns. The
  level means are the fixed-effects differences plus one constant, set so that their
  trial-weighted mean equals the observed mean correctness.
- **What it does to the numbers.** On the test run, RepLiQA qwen gives −0.007, −0.030, −0.054,
  −0.039 for ranks 2–5 and −0.840 for a miss; MIRAGE qwen gives −0.053, −0.082, −0.126, −0.099
  and −0.754.
- **Seen before the decision.** The test-run curve under both estimators. The section remains
  exploratory and declares no saturation level, so no claim depends on the choice.
- **The code follows in ticket 23.** `stats.py` is frozen. The change moves the tag
  `prereg-analysis` together with tickets 21 and 22, before any confirmation verdict (ticket 19).
  It is listed as a deviation in the appendix.

## Decision taken 2026-11-10: a mechanism check beside the replication prediction

Section 5 (e) adds a descriptive check of why β_W differs between the datasets. The prediction in
(d), its reason, its reading rule and the text of 1.3 and 3.6 stay as they are.

- **Why.** The prediction rests on one mechanism: the generators know more MIRAGE answers, so a
  miss costs less there. On the test run (2026-11-09) the prediction held for two generators, but
  the mechanism did not: P(correct | miss) was 0.08–0.10 on MIRAGE against 0.14–0.25 on RepLiQA,
  and No-Context was lower on MIRAGE for every generator. β_W was smaller because P(correct |
  Hit@5) was lower on MIRAGE (0.83–0.89 against 0.93–0.96). A confirmed prediction alone would
  credit the wrong mechanism, so the thesis reports the check beside it.
- **Seen before the decision.** The test-run values above, and the rank differences on MIRAGE
  (−0.05 to −0.13 for ranks 2–5 against rank 1, within-query; under −0.06 on RepLiQA).
  Oracle was about 0.95 on both datasets. Gold chunks below rank 1 were about as frequent on both
  (27–28% of hits), so the rank differences account for only part of the gap in P(correct |
  Hit@5). The rest is a hit at rank 1 doing worse on MIRAGE (0.88–0.92 against 0.94–0.97), where
  the other four chunks may distract.
- **No frozen file changes.** Every quantity comes from frozen functions (`stats.replication`,
  `stats.saturation`) or plain means over the trials, computed in the notebook, so the tag
  `prereg-analysis` does not move for this decision.

## Decision taken 2026-11-10: sub-question 1 with MiniLM-L12 at 512 tokens

Section 10 adds sub-question 1 with `minilm-l12-512` in place of `minilm-l12`: S, or Q_best −
Q_worst below a headroom lower bound of 0.20, pooled over blocks 0–2 and in block 0 alone. It is a
sensitivity analysis. The confirmatory S of section 6 still uses MiniLM-L12 at its native 128 tokens.

- **Why.** On the test run (2026-11-09) MiniLM-L12 was the worst block-0 model on both datasets, and
  its truncation of 250-word chunks drove most of block 0's spread on RepLiQA. With
  `minilm-l12-512` in its place, S fell from 0.41–0.50 to 0.15–0.21 per generator, and the spread
  in points from 0.26–0.33 to 0.09–0.14. On MIRAGE nothing changed: MiniLM-L12 stayed the worst at
  512 tokens (S 0.12–0.15 against 0.12–0.16). Without the analysis, a reader cannot tell how much of
  block 0's S comes from one model's input length rather than from the choice of model.
- **Pooled and block 0.** Over all three blocks MiniLM-L12 was not the worst model on the test run:
  gemma-2b-embeddings reached 0.15 accuracy on RepLiQA and 0.10 on MIRAGE (mean over generators)
  against MiniLM-L12's 0.53 and 0.73. The swap should therefore change the pooled S little, and block 0's S
  most. Both are reported.
- **How.** The notebook (§6) drops the `minilm-l12` trials, relabels the `minilm-l12-512` trials as
  `minilm-l12`, and runs `stats.headroom` on the result, once on all blocks and once on block 0.
- **Seen before the decision.** The test-run values above (report `research/first-hpc-run.md`
  §4.5). The analysis is a sensitivity analysis and changes no confirmatory reading.
- **No frozen file changes.** `stats.headroom` is frozen and used as it is, so the tag
  `prereg-analysis` does not move for this decision.

## Decision taken 2026-11-10: slx-v0.1 replaced by the next draw in its cell

`brahmairesearch/slx-v0.1` (block 1, cell T2 < 100M) is all-MiniLM-L6-v2, the roster's `minilm-l6`,
under another name. On the test run (2026-11-09) its top-10 lists and scores equalled `minilm-l6`'s
on every query of both datasets, its parameter count is the same, and linear CKA between the two is
1.000. Its card claims a fine-tune of `nreimers/MiniLM-L6-H384-uncased` but copies all-MiniLM-L6-v2's
card. Kept, one model would count twice in every analysis over all blocks.

- **Replaced, not removed.** Spec amendments §4.1 replaces a drawn model that cannot be used by the
  next draw in its cell, as for GeoEmbedding (decision of 2026-10-30). `slx-v0.1` is now in
  `load-failures.tsv` and `draw.py` was rerun. Cell T2 < 100M of block 1 now holds
  `MongoDB/mdbr-leaf-mt`, formerly block 2's draw, and block 2's cell holds
  `jinaai/jina-embedding-s-en-v1`. Every other cell is unchanged, and the count stays 29.
- **A guard against the next copy.** `python -m arena check --embeddings` embeds 200 RepLiQA windows
  (`config.DUPLICATE_PROBES`, drawn with `ANALYSIS_SEED`) with every model it checks, and fails if two
  models with different Hugging Face ids reach linear CKA 0.999 (`config.DUPLICATE_CKA`). The closest
  distinct pair on the test run had 0.94. `minilm-l12-512` shares its id with `minilm-l12` and is
  not compared with it.
- **Seen before the decision.** The test run's results for all 29 models, including `mdbr-leaf-mt`'s
  (report `research/first-hpc-run.md`). The replacement follows the draw rule, so no result chose it.
- **The tag.** `config.py` is frozen. `prereg-analysis` moves together with tickets 21, 22 and 23,
  before any confirmation verdict (ticket 19). Listed in the appendix's deviations.

## Decision taken 2026-11-11: the judge prompt names "too vague" with examples

A leniency check on the test run (`research/judge-leniency-check.md`) showed the panel accepting
No-Context answers that name the right topic in general words but not the reference's facts. Of 60
No-Context answers the panel called correct, the author marked 23 incorrect, 0.383 [0.261, 0.518],
above the 20% threshold fixed before labelling. No-Context is the floor of every headroom share, so
an inflated floor shrinks every share.

- **The change.** `JUDGE_SYSTEM` in `arena/prompts.py` now says "part of the essential information",
  as the labelling rule does, names an answer in general words without the reference's facts as too
  vague, and gives four of the labelling rule's invented examples: two incorrect (too vague, part
  missing) and two correct (shorter, more exact), so the judges do not turn strict on short correct
  answers. No example comes from a test-run answer. The prompt hash changes from `26e8b947350e`.
- **Checked before the main run.** `hpc/rejudge.py` judges the 81 leniency rows and the author's 150
  trial-run labels (RepLiQA, qwen3.5:9b, every condition) with both prompts and every judge. The
  revision is kept if the new panel rejects at least 12 of the 23 targets the author marked
  incorrect, and rejects at most 3 more of the author's correct answers than the old panel, over
  both sheets. Fixed before the re-judge ran. These rows are not the main run's label sample, so
  the validation of §1.3 stays untouched.
- **Kept although the keep rule failed (decided 2026-11-12).** The re-judge (HPC job 47732516)
  missed both thresholds narrowly: the new panel rejects 11 of the 23 targets (rule: 12) and 5 more
  of the author's correct answers (rule: at most 3; 8 of 130 against 3). The revision is kept
  anyway, and this is an override of a rule fixed in advance, reported as such in the thesis. The
  reasons: agreement with the author rises on both sheets (leniency sheet κ 0.425 → 0.583, trial-run
  sheet κ 0.842 → 0.887); the panel accepts fewer of the author's incorrect answers on both (23 → 12
  of 43, 9 → 5 of 58); and the binding test is still §1.3, the raters' labels on the main run's
  label sample, which neither prompt has seen. The cost is a slightly stricter panel; the 5 newly
  rejected correct answers are all RepLiQA and listed in `research/judge-leniency-check.md`, last
  section.
- **Not the revision of §1.3.** This change comes before the main run judges anything. The one
  revision §1.3 allows after a failed validation stays available.
- **The tag.** `prompts.py` is not frozen; listed in the appendix's deviations because the prompt
  differs from the pilot's and the test run's.
- **A judge-free check of the headroom.** A lenient judge raises No-Context most, which moves the
  floor of the headroom and of every share. Sub-question 1 is therefore also run with outcomes that
  need no judge (`stats.headroom(df, outcome=...)`, no code change): token recall on both datasets,
  and containment on MIRAGE only. RepLiQA's references are sentences, so containment is near zero
  even for Oracle (0.22 on the test run, headroom below 0.20). On the test run, every No-Context
  answer the author rejected had containment 0. Per dataset and generator, the thesis reports
  No-Context, the headroom, S and the best and worst model under the panel and under each
  judge-free outcome, side by side. The scales differ (token recall gives partial credit), so no
  pass mark is set. The thesis calls the result of sub-question 1 dependent on the judge if a
  judge-free outcome changes whether the shares are reportable (headroom lower bound against 0.20)
  or names a different worst model. On the test run neither happened. S was nearly equal on
  MIRAGE (0.12–0.16 under all three) and lower under token recall on RepLiQA (0.34–0.38 against
  0.41–0.50). Sensitivity, not confirmatory (§10).

## Decision taken 2026-11-12: No-Context weighted four times in the label sample

The leniency check (decision of 2026-11-11) found the panel too lenient on No-Context answers. At
weight 2 the label sample of spec amendments §3.2 held 21 No-Context trials, about 17 of them val,
too few to judge the panel on No-Context alone.

- **The change.** `annotate.NO_CONTEXT_WEIGHT` goes from 2 to 4. The sample holds 36 No-Context
  trials of 150 (about 29 val); the 13 other block-0 conditions keep 8–9 each, against 9–10 before,
  and the retriever trials fall from 119 to 105. The total, the strata per generator and dataset,
  and the dev/val split stay as they are, so the 120-item validation keeps its precision.
- **Per kind of trial.** `annotate.against_humans` adds `by_kind`: agreement with the human
  majority and its query-bootstrap 95% CI for No-Context, Oracle and retriever trials apart, with
  the caveat rule used per generator. If the whole CI for No-Context lies below 0.667, every
  headroom share carries a caveat: the floor is then not shown to be judged reliably.
- **What it cannot do.** The sample is drawn before any judge runs, so it cannot oversample the
  No-Context answers the panel accepts, where leniency shows. Of 36 No-Context trials about 9 will
  be panel-accepted, so the No-Context agreement is a coarse check; the judge-free outcomes of the
  decision of 2026-11-11 are the second one.
- **Seen before the decision.** The test run's No-Context verdicts and the author's leniency labels.
  No main-run label exists yet.
- **The tag.** `annotate.py` is frozen. `prereg-analysis` moves together with tickets 21, 22 and 23,
  before any confirmation verdict. Listed in the appendix's deviations.

## Decision taken 2026-11-06, in the code 2026-11-12: 1,000 queries and the last judge only where needed

David decided on 2026-11-06 to cut HPC time in two ways. Both stayed out of the code and of this plan
until 2026-11-12 (ticket 24).

- **1,000 queries per dataset**, down from 1,400 (section 1; spec amendments §7.1, decision 19).
  The power at the SESOI of 0.05 stays at about 0.76 (spec amendments §7.1). The first 700 stay, and
  the further 300 are the first 300 of the 700-query second draw, so the exploration set and every
  existing generation stay valid. The confirmation set falls from 1,250 to 850 queries. On the test
  run the 95% CIs of β_W were 0.04 to 0.08 wide against estimates of 0.65 or more; with 850 queries
  they widen by about √(1250/850) ≈ 1.2 (computed), far from the SESOI.
- **llama3.3:70b only where needed** (section 3; spec amendments §1.1, decision 20). On confirmation
  queries gemma4:12b and mistral-small3.2:24b judge first, and llama3.3:70b, the slowest judge, is
  asked only where they disagree or one vote is invalid. Where the two agree, the panel rule gives
  their verdict whatever the third vote is. On the test run's verdicts llama3.3:70b would have been
  needed on 4.0% of the RepLiQA and 5.6% of the MIRAGE confirmation trials, and dropping its other
  votes changed none of the 247,500 panel verdicts (computed). The exploration queries keep all three
  votes, since the judge validation and the agreement among the judges are computed there.
- **What it costs.** α among the judges over all trials would see llama3.3:70b mostly on hard
  cases, so it is computed on the exploration set only (first-HPC-run problems, minor).
- **Seen before the decision.** The test run's results, which neither choice depends on: the count
  was set by HPC time and power, and the judge order leaves every verdict unchanged.
- **The tag.** `config.py` and `judge.py` are frozen. `prereg-analysis` moves to the commit of
  ticket 24, before any confirmation verdict. Listed in the appendix's deviations.

## Decision taken 2026-11-16: the metric comparison gains a "worse" verdict

The reading rule of section 5 (c) calls a metric *worse* than Hit@5 if the 95% CI of its AUC
difference lies wholly below 0, as the mirror of *better*. *Better* and *worse* are checked before
*equivalent*, so a CI wholly inside (−0.02, 0) reads as worse, as one wholly inside (0, 0.02)
already read as better.

- **Why.** The rule had no verdict for a CI wholly below 0, so a metric that predicts clearly worse
  than Hit@5 read as *inconclusive*. On both test runs this hid the result for Hit@1, Hit@3 and
  Hit@10 (`docs/research/first-hpc-run.md`, finding 6; `.scratch/main-run/compare-runs/README.md`).
- **What it does to the numbers.** No AUC difference or interval changes, only the label. On test
  run 2 (2026-11-15, the author's provisional labels) Hit@1, Hit@3 and Hit@10 read *worse* for every
  dataset and generator (Hit@1 −0.10 to −0.17, Hit@3 −0.03 to −0.05, Hit@10 −0.06 to −0.11). MRR@5,
  nDCG@5 and Recall@5 keep their verdicts.
- **Seen before the decision.** Both test runs' metric comparisons. No confirmation query of the
  main run has a verdict yet.
- **The code follows in ticket 25.** `stats.py` is frozen. The change moves the tag
  `prereg-analysis` before any confirmation verdict (ticket 19). The notebook's claims file gains one
  claim per metric, "predicts worse than Hit@5". Listed in the appendix's deviations.

## 2026-11-12: the tag moves to the code of tickets 21 to 23

`prereg-analysis` moved from `948ac1b` to `d2dbf4c` on 2026-11-12, before any confirmation query has
a verdict. Between the two, four frozen files changed, each under a decision recorded above:
`stats.py` (sub-question 2 by fixed effects, ticket 23, 2026-11-10; every block in every analysis,
Hit@1 and Hit@3, the stability check, ticket 22, 2026-11-06), `annotate.py` (Krippendorff's α,
ticket 21, 2026-10-31; No-Context weighted four times and agreement per kind of trial, 2026-11-12),
`config.py` (`slx-v0.1` replaced, the cutoffs, block 2 in the roster) and `geometry.py` (the
duplicate guard, 2026-11-10). `prereg.require_frozen()` passes at `d2dbf4c`. The appendix lists the
move with the earlier ones.


## 2026-11-12: the tag moves to the code of ticket 24

`prereg-analysis` moved from `d2dbf4c` to `2d39834` on 2026-11-12, before any confirmation query has
a verdict. Between the two, `config.py` (1,000 queries, the judges in the order they are asked) and
`judge.py` (`settled`, the panel without the last judge where it is not needed) changed under the
decision of 2026-11-06 recorded above, and `stats.py` changed only in its docstring's query counts.
`prereg.require_frozen()` passes at `2d39834`. The appendix lists the move with the earlier ones.

## 2026-11-16: the tag moves to the code of ticket 25

`prereg-analysis` moved from `2d39834` to `5714b66` on 2026-11-16, before any confirmation query has
a verdict. Between the two, only `stats.py` changed among the frozen files: `metric_comparison` gained
the *worse* verdict under the decision of 2026-11-16 recorded above. `prereg.require_frozen()` passes
at `5714b66`. The appendix lists the move with the earlier ones.

## Decision taken 2026-11-16: hybrid retrieval as a descriptive table, outside the plan

`python -m arena hybrid` fuses BM25 with each embedding model by reciprocal rank fusion (RRF,
constant 60, equal weights; Cormack et al., SIGIR 2009) and reports Hit@1, Hit@3, Hit@5 and Hit@10
of BM25, the model alone and the fused ranking (`arena/hybrid.py`, written to `hybrid.csv`).

- **Why.** Thesis 1.3 leaves hybrid retrieval out, and chapter 6 names it as a direction. The stored
  rankings (`config.TOP_N` = 100 per condition) allow a look at it with no new embedding and no
  generation.
- **What it is not.** The hybrid ranking is not a condition (CONTEXT.md). No generator answers from
  it, so it enters neither the main question nor a sub-question and says nothing about answer
  correctness. The thesis reports it descriptively, in chapter 5 or 6, as added after the freeze.
- **Frozen files.** None changes. `hybrid.py` reads `metrics.retrieval_metrics` and `config`, and
  `cli.py` is not frozen, so the tag `prereg-analysis` stays where it is.
- **Seen before the decision.** Nothing. The first table came after it, from test run 2
  (`hpc-results/arena-data-t2`, 1,400 queries, all of them). Hit@5 of the fused ranking stayed below
  the better of its two parts for most models: on RepLiQA it beat BM25 (0.923) only with the five
  best models, by at most 0.017; on MIRAGE it helped the weaker models (up to +0.079) and fell 0.05
  to 0.105 below the strong ones. The main run's table replaces these numbers.

## 2026-11-28: the tag moves to the margin parameter and the renamed paths

`prereg-analysis` moved from `5714b66` to `fff3630` on 2026-11-28, before any confirmation query
has a verdict.
Between the two, six frozen files changed, and none of the changes alters an estimate.

- **`stats.py`** (`36da4c3`, 2026-11-25). `metric_comparison` takes the equivalence margin as a
  parameter. Its default stays `AUC_MARGIN` = 0.02, so every pre-registered verdict is unchanged.
  The parameter only lets the appendix repeat the verdicts at 0.01 and 0.03, as thesis 3.6 says.
- **`config.py`, `datasets.py`, `geometry.py`, `judge.py` and `annotate.py`** (`4a860f6`,
  2026-11-28). Docstrings name `docs/spec.md` and `data/main/` instead of the old file and folder
  names, and the default of `config.DATA_DIR` is `data/main`. The HPC run sets `ARENA_DATA_DIR`, so
  the default does not reach it.

`prereg.require_frozen()` passes at `fff3630`. The appendix lists the move with the earlier ones.

## Decision taken 2026-11-29: the raters labelled without the calibration step

Spec §3.3 has each rater label the 30 dev items, compare them with the author's labels and reread
the rule where they differ, and only then label the 120 val items blind. In the main run Joshua and
Bruno received the rater kit and labelled all 150 items in one pass, without the comparison. Their
labels stay as they are: the val items cannot be labelled blind a second time.

- **Why it happened.** The handover named the dev-first order of the sheet but not the comparison,
  and the rater kit does not stop after the dev items.
- **What it does.** The rule's text was the raters' only instruction, so the agreement among raters
  measures how far the rule alone carries. A rater who reads it more strictly than the others stays
  strict. On the val items one rater marked 44% of the answers correct, against 61% and 67% for the
  other two. The human majority, the reference of the validation path (section 3), is formed as
  planned.
- **Seen before the decision.** The three sheets and the raters' agreement among themselves, counted
  on the PC. No judge verdict was compared with any label before this entry.
- **Reporting.** The thesis names the skipped calibration in 3.5 and next to the agreement among
  raters in 4.1. The appendix lists it with the deviations. No frozen file changes and the tag stays.
