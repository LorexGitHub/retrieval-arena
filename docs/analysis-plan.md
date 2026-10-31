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

- 1,400 queries per dataset. The first 700 are drawn with seed 0. The other 700 are drawn with
  seed 1 from the answerable queries outside them. On RepLiQA they only come from documents no
  exploration query uses (spec amendments §7.1; `datasets.extend_sample`).
- **Exploration set:** the 150 trial-run queries, marked by the `exploration` flag in
  `queries.jsonl`, not by qid order. The gold rule, the estimands and the contrast family were
  developed on them.
- **Confirmation set:** the other 1,250 queries. The main question and the metric comparison are
  answered on them. Estimates over all 1,400 are secondary (`*_all`).
- The model comparison (sub-question 1) and the headroom use all 1,400 queries (board).
- The 150 labelled trials come from the exploration set only (§3.2), so labelling reveals nothing
  about the confirmation set.

## 2. Conditions

- **Block 0, the pre-registered roster:** minilm-l6, minilm-l12, mpnet, e5-small, gte-small,
  bge-small, bge-base, nomic, bge-large and qwen3-0.6b (gte-base if qwen3-0.6b fails, spec-v2.md §2).
  Then BM25, Oracle and No-Context.
- **Native lengths.** Each embedding model runs at its own maximum input length, capped at 512
  tokens (`config.MAX_SEQ_LENGTH`, board step 2). Each run records its real `max_seq_length`.
- **Sensitivity condition:** `minilm-l12-512`, MiniLM-L12 forced to 512 tokens (board step 3). It
  enters no confirmatory analysis and no correlation set. `stats.sensitivity` reports it in one
  line next to minilm-l12.
- **Block 1:** Qwen3-Embedding-4B and 8B, then the 9 models `draw.py` drew (spec amendments §4.1,
  `config.BLOCK_1`). It enters only the stopping rule, the size comparison and the geometry
  figures. **Every pre-registered analysis stays on block 0** (§4.4; `stats._retriever_trials`).
- Correlations and the main question use the 11 retriever conditions: the 10 block-0 models and
  BM25. Oracle and No-Context enter only the headroom (spec §9).

## 3. Outcome

- **Outcome:** the panel verdict, correct or incorrect against the reference answer
  (`judge_correct`). Token recall and ROUGE-L are sensitivity outcomes.
- **Panel rule** (§1.1; `judge.panel_verdict`): gemma4:12b, llama3.3:70b and mistral-small3.2:24b
  with the same prompt at temperature 0. The majority of the valid votes decides. When two valid
  votes disagree, gemma4:12b's vote decides if it is one of them. A trial with fewer valid votes
  has no verdict and drops out.
- **Validation path** (§1.3; `annotate.agreement`, `annotate.outcome`):
  1. The panel must reach κ ≥ 0.667 against the human majority on the 120 val items.
  2. If it fails, gemma4:12b alone becomes the outcome if it reaches κ ≥ 0.667 on the same items.
     It is named in advance, not picked as the judge that scores best.
  3. If gemma4:12b fails too, the judge prompt is revised once on the 30 dev items and the panel
     is validated once more on the val items. The thesis reports both rounds. If that fails as
     well, the run stops for a new decision.
- **Per generator,** the panel's κ on that generator's 40 val items is reported. A caveat attaches
  to that generator's conclusions only if the whole 95% CI lies below 0.667
  (`annotate.caveat`).
- **Also reported:** Fleiss' κ among the three judges over every main-run trial. Also gemma4:12b
  alone as a sensitivity outcome. The pilot κ of 0.873 is reported as the pilot result only.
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
  linear probability model with query fixed effects over the 11 retriever conditions
  (`stats.risk_difference`).
- **(b) Bridge.** Each block-0 model's effect on correctness against the best one, total and with
  Hit@5 held fixed. The share that runs through Hit@5 is reported only where the total effect is
  at least 4 bootstrap SEs (Freedman et al. 1992). It is not a causal mediation claim
  (`stats.bridge`).
- **(c) Metric comparison.** Within-query AUC of Hit@5, MRR@5, nDCG@5, Recall@5 and Hit@10.
  Each other metric is contrasted with Hit@5 by name, with a paired bootstrap 95% CI of the AUC
  difference (`stats.metric_comparison`).
- **Reading rule for (c):** a metric is *better* than Hit@5 if the 95% CI of its AUC difference
  lies wholly above 0. It is *equivalent* if the CI lies wholly within ±0.02. Otherwise it is
  *inconclusive*.
- **Reading rule for (a):** Hit@5 *predicts* correctness within a query if the 95% CI of β_W lies
  wholly above 0. The effect is *practically relevant* if the lower bound is at least the SESOI of
  0.05. The reading table on r_rm in evaluation-design §5.1 is reported as a descriptive reading.
- **(d) Replication prediction:** β_W(MIRAGE) < β_W(RepLiQA), because the generators answer more
  of MIRAGE without context. The datasets are independent samples, so each is resampled on its
  own and the CI is that of the difference of the draws. *Confirmed* if the 95% CI of
  MIRAGE − RepLiQA lies below 0, *contradicted* if above 0, otherwise *inconclusive*
  (`stats.replication`). P(correct | miss) is reported per dataset next to No-Context.
- **Descriptive:** the pooled, within-query and between-query associations of
  `stats.predictive_validity` (Pearson r, Kendall τ-b, rmcorr, within/between slopes, R², ICC).
  Also the share of queries whose metric varies across conditions. Metrics are not ranked by ΔR².

## 6. Sub-question 1: how much of the headroom does the choice of embedding model decide?

Confirmatory, on all 1,400 queries, per dataset and per generator.

- **Headroom first** (§2.3; `stats.headroom`): headroom = Oracle − No-Context.
  - If its 95% CI lower bound is at least 0.20, the headroom shares and their spread
    S = H_best − H_worst are reported. Best and worst are re-chosen in every resample.
  - Below 0.20, shares and S are not reported as results. The sub-question is then answered in
    correctness points, Q_best − Q_worst. It is below the SESOI if its 90% CI is, above it if
    its 95% CI is, and inconclusive otherwise.
- **SESOI 0.05** on the 0–1 correctness scale (`stats.SESOI`).
- **Contrast family:** 9 contrasts, each block-0 embedding model against the one with the highest
  observed correctness on the same queries (`stats.vs_best`). The test is a paired sign-flip
  randomization test with 10,000 permutations. Holm (α = 0.05) runs within each generator's
  family of 9.
- **Verdicts:** *worse* if Holm p < 0.05. *Equivalent* if the 90% CI lies within ±0.05 (TOST).
  Otherwise *inconclusive*. The 9 contrasts are also reported on the confirmation set alone.
- The 45 pairwise comparisons (`stats.pair_matrix`, `stats.pairwise`) are descriptive only.
- **Per dataset.** Raw values are not averaged across datasets. A model counts as better overall
  only if both datasets show the same sign (evaluation-design §4.2).

## 7. Sub-question 2: where does answer quality stop improving?

Exploratory (`stats.saturation`): query-adjusted correctness per rank of the first gold chunk
(1–5, miss), the isotonic curve, and the 90% CI of each level's difference to rank 1 (TOST at
SESOI 0.05). No single saturation level is declared.

## 8. Three generators

All from §2.3, decided 2026-10-16.

- Every analysis of sections 5–7 runs per generator on that generator's rows only. Holm stays
  within each generator's family.
- **Every claim must hold for each generator separately** (an intersection–union test, Berger
  1982), so no correction across generators is added. Where a claim fails for a generator, the
  thesis names it (`stats.claims_table`).
- **Across generators, one check:** Kendall's τ-b between each pair of generators' rankings of
  the 10 block-0 models by correctness, with a shared query-bootstrap CI. The generators rank the
  models alike if every pairwise lower bound lies above 0 (`stats.ranking_agreement`).
- The generator's own effect on correctness is not estimated.

## 9. Block 2, size and embedding spaces

- **Stopping rule** (§4.3; `stats.stopping_rule`, `stats.block_2_decision`):
  - S is the rmcorr of Hit@5 with the verdict on RepLiQA, per generator, over every retriever
    condition so far. S₀ uses block 0, S₁ uses blocks 0 and 1.
  - Stop if, for every generator, |S₁ − S₀| < 0.03 and the half-width of S₁'s 95% CI is below
    0.05. Otherwise run block 2 and stop after it.
  - Every block is reported, whatever the rule decides.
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
- θ = 0.6 and the original annotation
- token recall and ROUGE-L as outcomes
- gemma4:12b alone
- correction for judge unreliability (`stats.disattenuate`, reliability from the test-retest)
- condition-level correlations over the 11 retriever conditions (n = 11, ecological) and the
  comparison with MTEB ranks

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
tag `prereg-analysis` from `89067a1` to the commit that adds it. This is a deviation from the frozen code and is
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
