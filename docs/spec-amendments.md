# Amendments to the specification, October 2026

Status: **draft 2026-10-16**, for review. Amends [spec.md](spec.md). Terms follow
[CONTEXT.md](../CONTEXT.md). The reasons behind each amendment are in
[research/professor-feedback.md](research/professor-feedback.md), one section per suggestion of
the professor, numbered as here. "Board step N" means a row of the pre-run checklist in
`review-2026-10-11/r4/experiment-auditor.md`.

Revised 2026-10-16 after a review of this draft: three generators instead of one extra (§2), one
sample of 150 labelled trials instead of five extra label sets (§3.2), a fixed panel of three
judges (§1.2), and 1,400 queries per dataset (§7.1), cut to 1,000 on 2026-11-06 (decision 19).

| § | amendment | professor's suggestion |
|---|---|---|
| 0 | generator and judge become part of the record keys | needed by §1 and §2 |
| 1 | a fixed panel of three judges decides each verdict | several judges, majority vote |
| 2 | three generators from three families, each running the whole experiment | other generators |
| 3 | human labels stay binary; 150 labelled trials, up to five raters | a 0–10 human scale |
| 4 | one pre-registered block of further embedding models | add 10 at a time until scores stop changing |
| 5 | size compared inside model families | size against performance |
| 6 | CKA between embedding spaces, UMAP only as an illustration | visualise the embeddings |
| 7 | 1,000 queries per dataset (1,400 until 2026-11-06); queries 1–150 stay the exploration set | none (power for SESOI 0.05) |

## 0. Which records change shape?

Today one generator and one judge are fixed, so a trial is keyed by query and condition. §1 adds
judges and §2 adds generators. Both become part of the key, as if they had been factors from the
start.

| record | file | key today | key after |
|---|---|---|---|
| generation | `generations.jsonl` | qid, condition | qid, condition, generator |
| verdict | `judgments.jsonl` | qid, condition | qid, condition, generator, judge |
| trial | `trials.parquet` | query_id, condition | query_id, condition, generator |

- Generation rows already store `generator` and verdict rows already store `judge` (the Ollama
  tag returned by the call). Verdict rows gain `generator`. Rows written before this change have
  no `generator`. The readers fill in qwen3.5:9b, which wrote every one of them.
- `config.py` holds both lists. The generators are equal, ordered by size. The first judge has a
  role.

  ```python
  GENERATORS = ("nemotron-3-nano:4b", "qwen3.5:9b", "granite4.1:30b")  # equal; §2
  JUDGES = ("gemma4:12b", "llama3.3:70b", "mistral-small3.2:24b")  # first: tie-break judge; §1.2
  ```

  The environment variables `ARENA_GENERATOR` and `ARENA_JUDGE` are removed.
- `generate --generator TAG` and `judge --judge TAG` (default for both: every entry of the list).
  The resume sets use the new keys.
- `llm.check_model_pair` becomes `check_families(GENERATORS, JUDGES)`. Every judge family must
  differ from every generator family and from the other judges. No generator is Llama-3.1-8B.
- Every function in `arena/stats.py` analyses one generator, and the notebook runs each analysis
  once per generator. `stats.wide` raises if a (query_id, condition) pair occurs twice. Today
  `aggfunc="first"` would silently keep one of them.
- `CONTEXT.md`: **Generator** becomes "one of three LLMs that write answers. Each generator answers
  every trial on its own; generators are never mixed within an analysis." **Trial** becomes "one
  query run under one condition by one generator". **Verdict** becomes "the panel's
  correct-or-incorrect call …" and gains **Panel**.

## 1. How do three judges decide a verdict?

### 1.1 The panel rule

Three judges from three families, none from a generator family (§2), use the same prompt, schema and options
(`JUDGE_SYSTEM`, temperature 0). With binary verdicts, three valid verdicts always have a
majority.

| valid verdicts | panel verdict |
|---|---|
| 3 | the majority |
| 2 that agree | their verdict |
| 2 that disagree | the tie-break judge's verdict if it is one of the two, otherwise none |
| 0 or 1 | none |

A verdict is invalid only after the retry of board step 5. A trial without a panel verdict gets
`judge_status = "no_panel_verdict"` and drops out of the analysis, as a parse error does today.
The rule is one pure function in `arena/judge.py`:
`panel_verdict(votes: dict[str, int | None]) -> int | None`.

**Order of asking (2026-11-06, decision 20).** On confirmation queries gemma4:12b and
mistral-small3.2:24b judge first. llama3.3:70b is asked only where their votes leave the panel verdict
open, that is where they disagree or one of them is invalid after the retry. Where they agree, the
table above gives their verdict whatever the third vote is, so every panel verdict equals the full
panel's. The exploration queries keep all three votes on every trial, because the judge validation
and the agreement among the judges are computed there. `config.JUDGES` lists the judges in the order
they are asked; `judge.settled` decides when the last one is not needed.

### 1.2 Which judges?

The panel is fixed (decided 2026-10-16). Every judge grades every trial. There is no entry test
per judge and no backup judge; only the panel as a whole must pass validation (§1.3).

| slot | judge | family |
|---|---|---|
| 1 | gemma4:12b, tie-break (pilot: α = 0.873 on val) | Gemma (Google) |
| 2 | llama3.3:70b | Llama (Meta) |
| 3 | mistral-small3.2:24b | Mistral |

gpt-oss is not used as a judge. The Nemotron 3 Nano report describes post-training data written by
GPT-OSS-120B ([arXiv 2512.20848](https://arxiv.org/abs/2512.20848)), so a gpt-oss judge could
favour Nemotron's answers.

### 1.3 Validation

- **Agreement is Krippendorff's α** for nominal data, in every figure of this section and of §3.4
  (decided 2026-10-31; reasons in [analysis-plan.md](analysis-plan.md), last section; code in
  ticket 21).
- On the 120 val items of the label sample (§3.2): α of each judge and of the panel against the
  human majority (§3.3). The panel must reach α ≥ 0.667. α against the author's labels alone is
  reported next to it.
- **If the panel fails,** two steps, fixed now:
  1. gemma4:12b alone becomes the outcome if it reaches α ≥ 0.667 on the same items. It is named
     in advance, not picked as the judge that scores best on val.
  2. If gemma4:12b fails too, the judge prompt is revised once on the 30 dev items and the panel
     is validated once more on the 120 val items. The thesis reports both rounds. If that fails
     as well, the rest of the run waits for a new decision.
- **Per generator,** α of the panel on that generator's 40 val items is reported. Only if the whole
  95% CI lies below 0.667 does every conclusion that includes that generator carry a caveat: the
  judges are not shown to grade its answers reliably (decided 2026-10-16). A point estimate below
  0.667 alone triggers nothing, since 40 items leave about ±0.2.
- α among the three judges over every trial of the main run. It needs no human labels.
- gemma4:12b alone is a sensitivity outcome. The pilot α = 0.873 stays in the thesis as the pilot
  result, not as validation of this run.

### 1.4 Code

| file | change |
|---|---|
| `arena/judge.py` | keys per §0; `panel_verdict` |
| `arena/score.py` | `judge_correct` = panel verdict; one column `verdict_<judge>` per judge (`gemma4:12b` → `verdict_gemma4_12b`); `judge_status` |
| `arena/annotate.py` | `current_verdicts` returns each judge and the panel; `agreement` reports κ per judge, panel κ and Fleiss' κ; `retest` uses the tie-break judge |
| `arena/llm.py`, `arena/config.py`, `arena/cli.py` | `check_families`, `JUDGES`, `--judge` |

This replaces board step 13 (one second-family judge on 210 items).

**Checks.**
- A table test of `panel_verdict` over every combination of 0, 1 and invalid for three judges.
- A pipeline test with three fake judges, one of which returns text that cannot be parsed.
- With `JUDGES = ("gemma4:12b",)`, `agreement` on `data/trial-run` still reports val κ 0.873
  [0.772, 0.949].

## 2. How do the three generators run?

A finding seen with one generator may belong to that model. Three generators from three families
and sizes test whether it belongs to retrieval instead. This goes beyond professor-feedback.md §2,
which recommended one extra generator.

### 2.1 Which generators?

| generator | family | parameters | note |
|---|---|---|---|
| `nemotron-3-nano:4b` | NVIDIA Nemotron | 4B | Hybrid Mamba-2 model trained from scratch by NVIDIA, compressed from Nemotron-Nano-9B-v2. Reasoning is switched off ([model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)). |
| `qwen3.5:9b` | Qwen | 9B | Thinking is switched off (spec §4). |
| `granite4.1:30b` | IBM Granite | 30B | Dense, trained for RAG, Apache 2.0, released April 2026 ([model card](https://huggingface.co/ibm-granite/granite-4.1-30b)). Has no reasoning mode. |

- No generator shares a family with a judge (§1.2).
- `nemotron-3-nano:30b` is not used. It is a mixture of experts with 3.5B active parameters, so
  its size would not compare with the dense models.
- **A limitation the thesis names.** The Nemotron 3 Nano report (for the 30B model) describes
  post-training data written by Qwen3 and GPT-OSS-120B
  ([arXiv 2512.20848](https://arxiv.org/abs/2512.20848)). The 4B card names no teachers. Nemotron
  may therefore share some behaviour with the Qwen generator.
- **Leakage.** All three were released after `repliqa_4` (2025-06-09). The No-Context check of
  spec §4 runs per generator: the No-Context correct share, and a reading of the No-Context
  answers that state a specific fact of the reference (decided 2026-10-16).

### 2.2 How they run

- **Each generator runs the whole experiment on its own:** both datasets, every condition, every
  query. Everything is identical (decided 2026-10-16): the same top 5 chunks, the same prompt and
  the same options as spec §4 and §5, namely temperature 0, seed 42, `num_ctx 8192`,
  `num_predict 96`, and thinking off in the same request field.
- **Retrieval runs once.** Every generator reads the same retrieval rows.
- **No rotation.** Giving each trial to one generator in turn was considered and declined. Two
  conditions of one query would then differ in generator as well as in retriever, which breaks the
  within-query comparison, and no generator would answer every query.

### 2.3 What they report

All decided 2026-10-16.

- **Per generator:** every analysis of spec §9, including the main question, the headroom shares
  and the paired tests. Holm stays within each generator's test families.
- **Every claim must hold for each generator separately.** Requiring all three to pass is stricter
  than any single test, so no correction across generators is added (an intersection–union test;
  Berger, Technometrics 1982). Where a claim fails for a generator, the thesis names it.
- **Headroom first.** If a generator's headroom (Oracle − No-Context) has a 95% CI lower bound
  below 0.20, its headroom shares and their spread are not reported as results. Its sub-question is
  answered in correctness points instead: best minus worst embedding model, against SESOI 0.05.
  It is read as evaluation-design.md §4.2 reads a difference: below the SESOI if its 90% CI is
  (TOST; the spread is never negative), above it if its 95% CI is, otherwise inconclusive. The
  0.20 is a judgement fixed now; no published standard fixes it. Reason: if two embedding models
  get different verdicts on 15–25% of the queries, their difference over 1,000 queries has a 95%
  CI of about ±0.03, so a share of a headroom of 0.20 is known to within about ±0.15. Its CI then
  covers at most a third of the 0–1 scale and still tells a small share from a large one; with a
  smaller headroom it covers more. evaluation-design.md §5.2 asks for the headroom CI first,
  because the ratio is unstable near 0 (Fieller 1954).
- **Across generators, one check:** Kendall's τ between each pair of generators' rankings of the
  embedding models of blocks 0–2 (decision 13; block 0 only before 2026-11-06) by judge-correct share, with a query-bootstrap CI. New function:
  `stats.ranking_agreement`. The generators rank the models alike if the lower CI bound of every
  pairwise τ is above 0. The τ values are reported. The hit/miss gap is part of each generator's
  main question and is shown side by side, not tested again.
- **No third research question.** How much the generator itself moves correctness is not
  estimated; the three generators are a robustness check of the two questions.

**Labels.** 50 of the 150 labelled trials come from each generator (§3.2).

**Check.** `generate --generator granite4.1:30b --limit 5` writes rows tagged with that generator.
`trials.parquet` then holds three rows per (query, condition). Each generator's statistics use
only its own rows.

## 3. How are human labels made?

Human labels stay binary: correct or incorrect (decided 2026-10-16). The judge stays binary too.
The professor's 0–10 scale and a three-level scale were both considered and declined
([research/professor-feedback.md](research/professor-feedback.md) §3).

### 3.1 The labelling rule

The human rule must be the judge's rule. `JUDGE_SYSTEM` calls an answer correct if it "states the
essential information of the reference answer … even if it is worded differently, shorter, or
longer". On extra details the pilot labels departed from that rule (items 8, 13, 60 and 98 in
`judge-validation.md`), so the rule now says it explicitly.

| label | the answer … | pilot items as examples |
|---|---|---|
| correct (1) | states the essential information of the reference answer, or of any one reference answer. Other wording, a shorter answer and extra details are allowed. A detail more exact than the reference counts as extra, unless it contradicts the reference. | 8 (extra details), 98 ("30%" for "30% decrease"), 80 ("October 1, 2024" for "an October morning in 2024") |
| incorrect (0) | leaves out or gets wrong part of the essential information, contradicts the reference, gives a different fact, is too vague to check, or does not answer. | 42 (figurine right, wyvern missing), 9 (hardware right, capex-to-opex wrong), 93 (different app features), 2 ("45%" for "40%"), 3 (says the text does not mention it) |

An abstention is incorrect, as in spec §6. The item numbers are for this spec and the thesis.
Raters see invented examples instead (§3.3).

The 150 pilot labels are not relabelled. They cover qwen3.5:9b only and stay the pilot.
`judge-validation.md` lists the disagreements with their verdicts. κ = 0.873 stays as reported,
measured under the earlier wording of the rule.

### 3.2 Which trials get labels?

One sample of **150 trials** in total (decided 2026-10-16). It replaces the five extra sets of the
earlier draft, which came to 320 labels.

- **When.** The sample is drawn from the 150 exploration queries (§7.1) once all three generators
  have answered them, before any judge runs. The draw needs no verdict. The confirmation set of the
  main question is the other 1,250 queries (§7.1), so labelling costs it nothing.
- **Strata.** 50 trials per generator. Within a generator, 35 RepLiQA and 15 MIRAGE trials, spread
  over the 13 block-0 conditions as evenly as the counts allow. No-Context gets about four times
  the share of any other condition (36 of 150 trials, the others 8–9 each), because it sets the
  floor of every headroom share (raised from twice on 2026-11-12, decision 17).
- **Dev and val.** 10 dev and 40 val trials per generator: 30 dev and 120 val in total, split at
  random within the strata (seed `config.ANALYSIS_SEED`).
- **Precision.** The panel's α over the 120 val trials is the pre-registered check, as precise as
  in the pilot. Per generator, α rests on 40 val trials, about ±0.2 (evaluation-design.md §3.2
  gives ±0.20 at 50 trials), and is reported as descriptive.
- **Dropped with the extra sets:** the verdict-stratified floor check (`nc_pos`, `nc_neg`) and the
  false-accept check on retriever trials (`retr_pos`). Oversampling No-Context inside the 150 is
  the remaining floor check.
- The label sheet shows no condition, generator or verdict.

### 3.3 Several raters on the label sample

Up to five people can label (confirmed 2026-10-16). Every rater labels the same 150 trials of
§3.2, the sample the judges are validated on.

- **Raters.** Five in total if five are free, otherwise three. The author counts as one. An odd
  number gives every item a human majority.
- **Instruction sheet.** `docs/labelling-rule.md`, one page: the §3.1 rule with invented examples
  of each case. It quotes no labelled trial, so all 150 stay blind for every rater.
- **Calibration.** Each new rater first labels the 30 dev items, then compares them with the
  author's labels and rereads the rule where they differ. Then they label the 120 val items
  blind. Nobody discusses a val item before every rater is done.
- **Sheets.** `annotate --make-rater NAME` writes `annotation_<NAME>.csv`: the items and item
  numbers of `annotation.csv` in an order shuffled per rater, with an empty `human_correct`.
  Raters label it in the terminal with the rater kit (`rater-kit/label.bat`, a PowerShell
  script that needs nothing installed on Windows). They never get `annotation_key.csv`.
- **Human majority.** For each item, the label most raters gave. It is the reference for judge
  validation (§1.3).

A rater needs about 3 hours for 150 items (the board's estimate of about 1 minute per label).

### 3.4 What the labels report

1. **Human agreement on the 120 val items.** α among all raters, and the mean α over every pair
   of raters.
2. **Judge against humans on the 120 val items.** α of the panel and of each judge against the
   human majority. Next to it, the mean α of the panel with each single rater, which compares
   directly with the mean α between two raters. A panel inside the human range agrees with people
   about as well as they agree with each other.
3. **Per generator and per dataset,** the panel's α on that part of the val trials, with the caveat
   rule of §1.3.
4. **One 2 × 2 table per generator**, human label against panel verdict. The thesis reads the
   false accepts by hand and sorts them by kind, as `judge-validation.md` did for the pilot labels.

Every CI is a query bootstrap, as in `agreement` today.

### 3.5 Code

| file | change |
|---|---|
| `arena/annotate.py` | `make_sample` draws the §3.2 sample into `annotation.csv`; generator, dataset and condition go only into `annotation_key.csv`. `make_rater` writes a rater sheet (§3.3). `interactive` takes a sheet name. `agreement` reads every rater sheet into one long table (item, rater, human_correct) and reports §3.4. New pure functions: `human_majority`, `fleiss_kappa`, `pairwise_kappa`. |
| `arena/cli.py` | `annotate --sheet NAME` (default `annotation.csv`), `annotate --make-rater NAME` |
| `docs/labelling-rule.md` | new: the one-page sheet for raters (§3.3) |
| `rater-kit/label.bat`, `rater-kit/label.ps1` | new: the terminal labeller raters run on Windows without Python (§3.3) |
| `docs/RUNNING.md` | the labelling line points to `labelling-rule.md` |
| `CONTEXT.md` | new term **Human majority**: the label most human raters gave on a trial; the reference for judge validation |

**Checks.**
- With only `annotation.csv` present, `agreement` still reports val κ 0.873 [0.772, 0.949].
- `fleiss_kappa` matches a value worked out by hand on a small fixture. `human_majority` of
  three raters returns the majority on every combination.
- A rater sheet has the same item numbers as `annotation.csv`, another row order, and no column
  that names a condition, generator or verdict.
- `make_sample` on a fixture with three generators returns 50 trials per generator, 35/15 by
  dataset, and the 10/40 dev/val split per generator.

## 4. Which further embedding models run?

### 4.1 The draw

A script, `docs/research/roster-block/draw.py`, draws the block from MTEB tag `2.24.14` and the
results repository at commit `4961acc`. It writes `roster-block.tsv` with key, Hugging Face id,
`n_parameters`, mean nDCG@10, cell, `adapted_from` and the reason for each choice or skip.

1. **Pool.** Open-weight, text-only embedding models with results on all 10 MTEB(eng, v2)
   retrieval tasks and a known `n_parameters`.
2. **Deduplicate.** At most one model per `adapted_from` base. No model adapted from a roster
   model, and no other size of a roster model's series, such as `intfloat/e5-base-v2`. The script
   lists the excluded series.
3. **Cells.** Terciles of mean retrieval nDCG@10 × three size bands (< 100M, 100M–1B, > 1B
   parameters) give 9 cells.
4. **Draw.** One model per cell, seed `config.ANALYSIS_SEED`. If a model does not load in
   sentence-transformers or does not fit the HPC GPU, the next draw in the same cell replaces it.
   The script logs the reason.

The script also prints the pool counts and the size correlation quoted in professor-feedback.md,
so they become reproducible. It reproduces 215 models with a result file for all 10 tasks and 194
of them open-weight. It counts 111 with `adapted_from` set, not 113, and Spearman 0.51 over the
pool of 183, not 0.47. The quoted numbers came from a throwaway regex parser that read computed sizes
such as `int(7.56 * 1e6)` as unknown. A regex reading of that kind, checked once by hand and not
kept, gives 183 sized models and 0.47 again. The script reads the source with `ast` and keeps the
computed sizes.

How the draw applies the rules (2026-10-18):

- **Embedding model** means `model_type` dense: the one sparse and the one late-interaction model
  leave the pool.
- **The roster** is block 0, its fallback gte-base and Qwen3-Embedding-4B and 8B.
- **A roster model's series** covers its other sizes, earlier versions and pre-training stages, such
  as `intfloat/e5-base`, `intfloat/e5-small-unsupervised` and `nomic-embed-text-v1-unsupervised`.
  A model adapted from any of them is out too, e.g. `Snowflake/snowflake-arctic-embed-s`. So is a
  model whose `adapted_from` chain ends at the same base as a roster model's.
- **When the series rule was settled.** The first draws counted only other sizes of the same version
  as a series. They drew `intfloat/e5-base` (e5 v1), then `nomic-embed-text-v1-unsupervised` and
  `snowflake-arctic-embed-s` (adapted from `e5-small-unsupervised`). Each was widened to the rule
  above for consistency with "family-deduplicated", after its draw had been seen. Every widening
  reshuffles all cells, since the draw is one permutation of the eligible pool. The rule has not
  changed since the draw below.
- **Cells before deduplication.** The terciles are cut over the pool after the roster exclusions.
  The at-most-one-per-base rule then applies in the draw: a model whose base a chosen model already
  has is skipped. Deduplicating first would need a rule for which model of a base stays.
- **Loads in sentence-transformers** means the repository ships a sentence-transformers
  configuration (`modules.json`) at the pinned commit. Without one, sentence-transformers would guess
  mean pooling. `load-failures.tsv` lists each model that fails, with its reason; the script reads
  it, so the replacement is reproducible.
- **Fits the HPC GPU** means 16-bit weights of at most 40 GB (`draw.HPC_GPU_GB`). This is an
  assumption: the HPC GPU's memory is not yet recorded. The largest drawn model, gemma-2b-embeddings,
  needs about 5 GB.
- **Prompts** are those of MTEB's loader or of the model's own sentence-transformers configuration
  at the pinned commit.
- **The load-and-encode check** is `python -m arena check --embeddings` (board step 6). `--models`
  limits it to some models and `--no-ollama` skips the generator and judge checks.
- Models above 1B parameters load in bfloat16 (`EmbeddingSpec.dtype`, part of the cache key).
- **One model under two names** counts as unusable too. `slx-v0.1`, drawn for block 1, turned out on
  the test run to be all-MiniLM-L6-v2 (decision 15). The load-and-encode check now fails if two models
  with different Hugging Face ids reach linear CKA 0.999 on 200 RepLiQA windows.

### 4.2 Blocks

- **Block 0** is the roster of spec §2: 10 embedding models.
- **Block 1** is Qwen3-Embedding-4B and 8B (§5), plus the 9 drawn models: 11 embedding models.
- **Block 2:** 8 more models, drawn the same way from the cells, without the models already drawn
  (drawn 2026-10-30; the cell T3 < 100M had none left). It always runs (decision 13).

`EmbeddingSpec` gains `block: int`, `family: str` and `n_parameters: int`. `trials.parquet` gains
`block`.

### 4.3 The stability check (was: the stopping rule)

Changed by decision 13 (2026-11-06): the check is reported and no longer decides whether block 2
runs.

- S = the repeated-measures correlation of Hit@5 with the panel verdict
  (`stats.predictive_validity(df, "hit@5")["r_rm"]`), on RepLiQA, per generator, over every
  retriever condition so far, with BM25.
- S₀ uses block 0, S₁ blocks 0 and 1, S₂ blocks 0 to 2.
- A block leaves the result **stable** if, for every generator, its S differs from the one before
  by less than 0.03 and the half-width of its 95% CI is below 0.05.
- In principle, blocks are added until one leaves the result stable. This thesis runs all three
  and stops after block 2 whatever the check says. Report every block.

S₀ already rests on 15,400 trials per generator (11 retriever conditions × 1,400), so S will most
likely be stable after block 1 (inference). The thresholds 0.03 and 0.05 are fixed now.

### 4.4 What the blocks change

Changed by decision 13 (2026-11-06). Every pre-registered analysis of spec §9 uses the embedding
models of all three blocks: the main question, the metric comparison, sub-question 1 with its
contrasts against the best model (28 if all 29 models load), and the ranking agreement across
generators. Sub-question 1 also reports S per block as a consistency check (analysis plan §6).
The blocks also feed the size ladders (§5) and the embedding-space figures (§6). Block 0 alone is
reported as a sensitivity analysis.

The judge never sees the condition, so the validation should carry over to the new models
(inference). The thesis states it as a limitation; no labels are added per model.

## 5. How is size compared?

- **Three ladders.** bge-en-v1.5 (small, base, large), all-MiniLM (L6, L12) and
  Qwen3-Embedding (0.6B, 4B, 8B). The first two are in block 0. Qwen3-Embedding-4B and 8B come
  in block 1.
- **Size** is MTEB's `n_parameters` at tag `2.24.14`, copied into `EmbeddingSpec` by the §4.1
  script. It counts the embedding layer too.
- **Per ladder,** plot the judge-correct share and the headroom share against log₁₀ size, with
  query-bootstrap CIs, on both datasets, one line per generator.
- **Adjacent steps** use the existing paired test (spec §9, SESOI 0.05), with Holm over the five
  steps per dataset and generator.
- **One descriptive scatter** of every embedding model: size against judge-correct share,
  coloured by family, with Spearman's ρ. The caption says "descriptive, n = 21".
- **A known confound.** MiniLM-L12 truncates at 128 tokens and L6 at 256 (trial-run finding 1),
  so the MiniLM step mixes size with input length. The thesis says so.

New function: `stats.size_ladders(df)`, grouping by `family` and ordering by `n_parameters`.

## 6. How are the embedding spaces compared?

### 6.1 The evidence figure

- **Linear CKA** between every pair of embedding models on one seeded sample of 5,000 RepLiQA
  chunks, from the cached corpus vectors. Linear CKA = ‖YᵀX‖²_F / (‖XᵀX‖_F ‖YᵀY‖_F), with centred
  columns (Kornblith et al., ICML 2019). It works across different embedding widths.
- **Beside it, per pair:** the mean top-5 Jaccard overlap over queries, from the retrieval runs.
  Also the share of queries where both models get the same panel verdict, per generator.
- **Three heatmaps** in one model order, from hierarchical clustering on CKA.
- **One number:** Spearman's ρ between the CKA values and the verdict-agreement values of the
  pairs, marked descriptive because pairs share models.

New module `arena/geometry.py` with the pure functions `linear_cka`, `topk_jaccard` and
`verdict_agreement`. `python -m arena geometry --dataset repliqa` writes `geometry.json`. The
notebook draws the figures.

**Checks.** `linear_cka(X, X)` is 1. It does not change when X is rotated orthogonally or
scaled. It is near 0 for X against an independent random matrix.

### 6.2 The illustration, optional

For one or two questions, a UMAP of the question, its gold chunk and its top 20 chunks under
minilm-l6 and qwen3-0.6b. The seed and parameters go into the caption, which calls it an
illustration. It is drawn only in the notebook and needs `umap-learn`.

## 7. How large is the run, and where does it run?

### 7.1 Queries

- **1,000 queries per dataset since 2026-11-06** (decision 19), cut from 1,400 for HPC time. 1,000
  queries keep the power at the SESOI of 0.05 at about 0.76 (next bullet). The first 700 stay, and
  the 300 further queries are the first 300 of the 700-query second draw: with more than 4,117
  queries left to draw from (RepLiQA about 13,500, MIRAGE 6,860), `random.sample` takes the same
  branch for 300 and for 700, and its first picks do not depend on how many it draws
  (`tests/test_sample.py`). Every generation made for these queries stays valid. The confirmation set
  becomes 850 queries; the bullets below keep the counts of the 1,400-query plan.
- **1,400 queries per dataset** (decided 2026-10-16), up from 700 in spec §1. With 700, the 9
  "vs best" contrasts detect a gap of about 0.08 at 80% power, and gaps at the SESOI of 0.05
  mostly stay inconclusive. 1,000 queries raise the power at 0.05 from 0.59 to 0.76
  (`review-2026-10-11/r3/methodologist.md`). The board's minimum detectable difference at 700 is
  0.055–0.070 (SD 0.40–0.51, `r4/experiment-auditor.md`). Scaled by 1/√n, it reaches 0.05 at
  about 850–1,400 queries (computed). 1,400 covers the pessimistic end.
- **The existing 700 stay.** `datasets.sample_queries` draws a different sample when `n` changes,
  so the 700 further queries are drawn on their own: from the answerable queries outside the
  existing 700, seed `config.SAMPLE_SEED + 1`. On RepLiQA they come only from documents that no
  exploration query uses. RepLiQA's split has about 14,000 answerable queries and MIRAGE 7,560
  ([research/qa-datasets.md](research/qa-datasets.md)), so both have enough.
- **Exploration and confirmation.** The exploration set is the first 150 queries of the existing
  sample by qid, the queries of the trial run. It stays as it is (decided 2026-10-16). An explicit
  `exploration` flag in `queries.jsonl` marks it, because qid order would let new queries slip
  into "the first 150". The other 1,250 queries are the confirmation set for the main question and
  the metric comparison; estimates over all 1,400 are secondary. The model comparison and the
  headroom use all 1,400 (board).
- **Code.** `config.N_QUERIES = 1000` (1400 until 2026-11-06). `datasets.extend_sample` appends the new draw and sets the
  flag. `--set exploration | confirmation` selects queries by the flag; `--limit` stays for smoke
  tests.

**Checks.** Every query of the current sample is in the new `queries.jsonl`, unchanged. Exactly 150
queries carry the flag, and they are the trial-run queries. On RepLiQA no new query shares a
document with an exploration query.

### 7.2 Run size

| | conditions | datasets | queries | trials | verdicts (× 3 judges) |
|---|---|---|---|---|---|
| board plan today | 14 (2 anchors, BM25, 10, `minilm-l12-512`) | 2 | 700 | 19,600 | 19,600 (× 1) |
| each generator | 25 (adds 11 from block 1) | 2 | 1,400 | 70,000 | 210,000 |
| **three generators** | 25 | 2 | 1,400 | **210,000** | **630,000** |

Block 2 always runs (decision 13). With its 8 models it adds 22,400 trials per generator (8 × 2 ×
1,400): 67,200 trials and 201,600 verdicts, so the three generators come to 277,200 trials and
831,600 verdicts (computed).

With 1,000 queries (decision 19) every count above falls by 2/7, and llama3.3:70b judges the
confirmation trials only where the other two judges leave the verdict open (decision 20): on the test
run 4.0% of them on RepLiQA and 5.6% on MIRAGE (computed from the test run's verdicts).

Labels: every rater labels the 150 trials of §3.2, about 3 hours each. That is 450 labels with
three raters and 750 with five.

The HPC runs Qwen3-Embedding-4B and 8B, the three generators, llama3.3:70b and
mistral-small3.2:24b, with `ollama serve` and `OLLAMA_URL` pointing to it (confirmed 2026-10-16).
Each model digest is recorded, as `manifest.py` does today
([research/local-llm.md](research/local-llm.md)). Run time is not a constraint (the author,
2026-10-16).

## 8. Decisions taken

1. **The HPC runs Ollama** (2026-10-16). Generation and judging keep one transport.
2. **Up to five raters** (2026-10-16). They replace the board's 50-item second rater (§3.3).
3. **Three generators, each running the whole experiment, no rotation** (2026-10-16):
   nemotron-3-nano:4b, qwen3.5:9b and granite4.1:30b, everything identical (§2).
4. **150 labelled trials in total** (2026-10-16), 50 per generator, 35 RepLiQA and 15 MIRAGE each,
   No-Context oversampled (§3.2).
5. **A fixed panel** of gemma4:12b, llama3.3:70b and mistral-small3.2:24b, with no entry test and
   no backup judge, and a two-step path if it fails validation (§1.2, §1.3).
6. **Per-generator caveat** only when the whole α interval lies below 0.667 (§1.3).
7. **Every claim must hold for each generator;** the generators rank the models alike if every
   pairwise τ has a lower bound above 0; no third research question (§2.3).
8. **Headroom rule:** below a lower bound of 0.20, a generator's sub-question is answered in
   correctness points (§2.3).
9. **1,400 queries per dataset;** queries 1–150 stay the exploration set (§7.1). Cut to 1,000 by decision 19.
10. **Generators side by side** in the thesis (§10).
11. **The analysis plan is frozen** in [analysis-plan.md](analysis-plan.md) under the tag
    `prereg-analysis` (2026-10-18). With it: β_W is read against 0 and the SESOI, the MIRAGE
    replication prediction stays, there is no PPI correction of the verdicts, and the θ sensitivity
    is 0.6. The reasons are in that note.
12. **Krippendorff's α replaces Cohen's κ** in judge validation (2026-10-31). The pass mark stays
    0.667, which Krippendorff states for α only (§1.3; reasons in the analysis plan's last
    section; code in ticket 21).
13. **Every block always runs and enters every analysis** (2026-11-06). Blocks 1 and 2 run
    whatever the data show. The main question, the metric comparison and sub-question 1 use the
    embedding models of blocks 0–2. Sub-question 1 adds S per block as a consistency check. The
    stopping rule becomes a reported stability check (§4.3, §4.4; reasons in the analysis plan's
    last section; code in ticket 22).
14. **Hit@1 and Hit@3 join the metric comparison** (2026-11-06). `config.CUTOFFS` becomes
    (1, 3, 5, 10) and the metric comparison contrasts both with Hit@5 (analysis plan §5 (c) and
    last section; code in ticket 22).
15. **`slx-v0.1` replaced by the next draw in its cell** (2026-11-10). It is all-MiniLM-L6-v2 under
    another name. `mdbr-leaf-mt` moves from block 2 to block 1, `jina-embedding-s-en-v1` joins
    block 2, and the load check gains a duplicate guard (§4.1; analysis plan, last section).
16. **The judge prompt names "too vague" with examples** (2026-11-11). On the test run the panel
    accepted 23 of 60 No-Context answers the author marked incorrect. `JUDGE_SYSTEM` gains a
    sentence on vague answers and four invented examples from the labelling rule; checked with
    `hpc/rejudge.py` before the main run. It is not the one revision of §1.3, which stays
    available (analysis plan, last section; `research/judge-leniency-check.md`). The check missed
    its keep rule narrowly; the revision is kept as a recorded override (2026-11-12), because
    agreement with the author rose on both checked sheets.
17. **No-Context weighted four times in the label sample** (2026-11-12). The test run showed the
    panel lenient on No-Context answers, and at weight 2 the sample held only 21 of them. At weight
    4 it holds 36; every other block-0 condition keeps 8–9, the total stays 150. Agreement is also
    reported for No-Context, Oracle and retriever trials apart, with the caveat rule of §1.3: if
    the whole 95% CI for No-Context lies below 0.667, every headroom share carries a caveat
    (analysis plan, last section).
18. **The three generators stay although all were released after `repliqa_4`** (2026-11-12). No
    generator is replaced by an older one and none is added. On the test run the reference answer
    appears in about 1% of the RepLiQA No-Context answers of each generator, against 16% to 22%
    under Oracle, and No-Context token recall (0.135 to 0.177) lies in the range the RepLiQA paper
    reports for models released before the data. This shows no memorisation but gives no
    guarantee; the thesis names it as a limitation (`research/training-data-overlap.md`,
    "Decision").
19. **1,000 queries per dataset** (2026-11-06, in the code 2026-11-12). Cut from 1,400 for HPC
    time; the first 700 stay and the further 300 are a subset of the earlier draw, so no generation
    is lost. The confirmation set becomes 850 queries (§7.1; analysis plan, last section; ticket 24).
20. **llama3.3:70b judges confirmation trials only where the other two leave the verdict open**
    (2026-11-06, in the code 2026-11-12). Every panel verdict stays the full panel's; the
    exploration queries keep all three votes (§1.1; analysis plan, last section; ticket 24).

## 9. Order of work

1. Approve this spec.
2. On the HPC, check over about 20 trials that every generator and judge accepts the identical
   request, and that thinking stays off for nemotron-3-nano:4b and qwen3.5:9b.
3. Run the §4.1 script and add block 1 to `config.py`, before board step 6, so the block is
   checked and embedded in the same run.
4. Board steps 0–10. The §0 key change lands with the code of steps 2–5.
5. The analysis tag of board step 9 includes §1.1, §1.3, §2.3, §4.3, §5, §6.1 and §7.1.
6. Draw the 700 further queries and set the exploration flag (§7.1). Retrieve once. Generate the
   exploration queries with all three generators on both datasets.
7. Draw the §3.2 sample. Write `docs/labelling-rule.md` and start the raters (§3.3).
8. Judge the exploration queries with the panel (§1.2), then validate on the 120 val trials
   (§1.3).
9. Board step 11 for the rest: generate the confirmation queries and block 1 with all three
   generators, judge with the panel, score.
10. Generate and judge block 2 with all three generators, then compute S₀, S₁ and S₂ (§4.3,
    decision 13).
11. `geometry` and the analysis notebook.

## 10. What goes into the thesis?

Tables give one column per generator and figures show the generators as colours. Per-generator
detail goes to the appendix (decided 2026-10-16).

| § | method | results | pages |
|---|---|---|---|
| 1 | the panel rule | panel α, per-judge α, α among the judges | ~1 |
| 2 | the three generators | hit/miss gap and headroom per generator, pairwise Kendall's τ | ~1.5 |
| 3 | the labelling rule and the raters | human agreement, panel against the human majority, agreement per generator | ~0.5 |
| 4 | the draw and the stability check | S₀, S₁, S₂, S per block for sub-question 1 | 0.5–1 |
| 5 | the ladders | one ladder figure, one scatter | ~1 |
| 6 | CKA | one heatmap figure, optional illustration | 0.5–1 |

About 5 pages in total. In a 30–40 page thesis they must replace material, not add to it
(professor-feedback.md, ranking).
