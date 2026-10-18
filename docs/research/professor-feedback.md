# What should the thesis do with the professor's six suggestions of 2026-10-13?

Researched 2026-10-15 against the papers themselves (arXiv, ACL Anthology, PMLR, PLOS, Europe PMC abstracts), MTEB source at tag `2.24.14`, the MTEB results repository at commit `4961acc`, Hugging Face model cards and the Ollama library. The setup it refers to is `arena/config.py` and `docs/spec-v2.md`. Numbers on this project's judge come from [judge-validation.md](judge-validation.md).

## Question

The professor saw the brief of 2026-10-13 and suggested six things:

1. Several judges from different LLM families, decided by vote ("2 of 3 agree, that score wins").
2. Other generators besides qwen3.5:9b.
3. Human labels on a 0–10 scale instead of fits (1) / does not fit (0).
4. More embedding models: start with 10, add 10 at a time from the ~150 on MTEB, stop when the scores stop changing.
5. How embedding-model size relates to performance.
6. A way to visualise the embeddings.

For each: what the literature says, what it changes in this design, its pitfalls, and whether to adopt it.

## Answer

- **1. Judge panel: adopt, modified.** Three binary judges from three families, none of them Qwen, decided by majority. With binary verdicts and three judges a majority always exists, so no tie rule is needed. Validate the panel on the existing 150 human labels; no new labelling. Do not move the judges to a 0–10 scale. About 1 page.
- **2. Other generators: adopt, reduced.** Add one larger generator from the same family (qwen3.5:27b on the HPC) on RepLiQA only, over the full roster, as a robustness check. The cost is not compute. It is about 60 extra human labels to show the judge also works on the new generator's answers. About 1.5 pages.
- **3. 0–10 human scale: decline for correctness.** The outcome is binary by design, the κ = 0.873 validation is binary, and a 0–10 label would need a fixed cut-off back to binary. At most, add a third "partially correct" option to the labels you still have to make. A graded *chunk relevance* label is a separate question and not worth it here. 0 to 0.25 pages.
- **4. More embedding models: adopt one pre-registered block, not open-ended stopping.** The real pool is 215 embedding models with complete MTEB(eng, v2) retrieval results, 194 of them open-weight, and 113 of those declare that they are adapted from another model. Add one block of up to 10 chosen in advance by a stratified, family-deduplicated rule, with a stopping rule fixed now. About 0.5–1 page.
- **5. Size vs performance: adopt, as within-family size ladders.** The roster already has bge-small/base/large and MiniLM-L6/L12. Add Qwen3-Embedding-4B and 8B to complete the Qwen ladder. A correlation over 10 mixed embedding models can only be descriptive. About 1 page.
- **6. Visualising embeddings: adopt, modified.** The figure that carries evidence is a CKA heatmap between the embedding models, computed on cached vectors. A UMAP picture of one or two questions can illustrate the method, labelled as an illustration. About 0.5–1 page.

Together this is about 5 pages. That fits in a 30–40 page thesis only if it replaces material, not adds to it (see the ranking).

## Findings

### 1. Several judges with majority voting

**What the literature says.**

- **Panels of LLM judges.** Verga et al. replace one large judge with "a PoLL composed of a larger number of smaller models" from "disjoint model families". The panel "outperforms a single large judge", "exhibits less intra-model bias" and is "over seven times less expensive" ([Verga et al. 2024][poll]; arXiv preprint only, see Not verified).
  - Their panel is Command R, Claude-3 Haiku and GPT-3.5. On QA they use "max voting, as all judgements are binary [correct, incorrect]". On Chatbot Arena they switch to "average pooling because judgements are scores ranging from 1-5 and a three judge panel often does not produce a clear majority decision" ([HTML][poll-html]).
  - On single-hop QA the panel reaches Cohen's κ of 0.763 (NQ), 0.906 (TriviaQA) and 0.867 (HotpotQA) against human labels ([HTML][poll-html]). Their setting, reference-guided binary QA, is the same as ours.
- **Voting over samples.** Self-consistency "samples a diverse set of reasoning paths … and then selects the most consistent answer by marginalizing out the sampled reasoning paths" ([Wang et al., ICLR 2023][selfcons]). That is voting over samples from *one* LLM. At temperature 0 our judge returns the same verdict every time (150 of 150 identical, [judge-validation.md](judge-validation.md)), so self-consistency does not apply as configured. It only shows that voting helps when errors are not perfectly correlated.
- **Errors are correlated across LLMs.** Goel et al. find that "LLM-as-a-judge scores favor models similar to the judge" and that "model mistakes are becoming more similar with increasing capabilities" ([ICML 2025][goel]). A vote only removes errors that the judges do not share.
- **Agreement among the judges** is measured with Fleiss' κ, which generalises κ to more than two raters ([Fleiss 1971][fleiss]), or Krippendorff's α (see [judging.md](judging.md) §4).

**How it fits this design.**

- **The voting rule is trivial for binary verdicts.** With three judges and two values, one value always has at least 2 votes. No tie rule is needed.
- **Why "2 of 3 give the same score" breaks on a 0–10 scale, and the median fixes it.** Three scores on 0–10 can all differ (7, 8, 9), and then there is no majority. That is exactly why PoLL averaged instead of voting on its 1–5 scale. The median of three is the natural generalisation (my derivation):
  - If two scores are equal, the median is that score. Sorted, the pair sits either in positions 1–2 or 2–3, and both include the middle position. So the median always returns the "2 of 3" winner when one exists.
  - If all three differ, the median is the middle one and is still defined. It is not pulled by one outlying judge, unlike the mean.
  - On 0/1 verdicts the median of three *is* the majority vote.
- **No new human labels.** Run the two added judges on the 150 trials that already have human labels. The 30 dev trials may be used to fix the prompts; the 120 val trials decide. This reuses the pre-registered protocol (`spec-v2.md` §7).
- **The panel's gain cannot be shown statistically on 120 labels (inference).** The single judge's κ is 0.873 with a CI of 0.772 to 0.949. If every disagreement were independent, three judges at the single judge's 94.2% agreement would agree with the human 99.0% of the time (0.942³ + 3 · 0.942² · 0.058; computed). Our judge's errors, though, are mostly leniency on partial answers, which other LLMs plausibly share ([Goel et al.][goel]). A realistic gain is a few of the 7 val disagreements. On 120 items that is inside the CI. Report the panel's κ, the single judge's κ, and McNemar's count of discordant items, and claim no more than that.
- **Compute.** The main run has 13 conditions × 700 questions × 2 datasets = 18,200 trials (computed). Two more judges add 36,400 verdicts. The current judge takes 0.74 s per verdict on the local GPU ([trial-run.md](trial-run.md) finding 10). Larger judges belong on the HPC.
- **Family constraint.** The generator is Qwen, so all three judges must come from other families. The harness only checks one judge against the generator (`arena/llm.py`, `check_model_pair`); it would have to check all three. Candidates in the Ollama library: `gemma4:12b` (the validated one) or `gemma4:31b` ([Ollama][ollama-gemma4]), `llama3.3:70b` ([Ollama][ollama-llama33]), `mistral-small3.2:24b` ([Ollama][ollama-mistral]), and `gpt-oss:20b`/`120b` ([Ollama][ollama-gptoss]). On binary short-answer QA, a 70B Llama judge reached π 0.88 against 0.96 between humans (Thakur et al., via [judging.md](judging.md); flagged there as to be checked against the paper's table).

**Pitfalls in the professor's version.**

- On a 0–10 scale "2 of 3 agree" often has no majority (PoLL's own reason for averaging).
- Three judges from *related* families (e.g. two Llama fine-tunes) do not give independent votes.
- A panel is a new instrument. The κ = 0.873 belongs to gemma4:12b alone and does not transfer to the panel without re-running the validation.

**Recommendation: adopt in a modified form.** Protocol, to be written into the spec before the main run:

1. Judges: gemma4:12b plus two judges from two further families, none Qwen (e.g. `llama3.3:70b`, `mistral-small3.2:24b`). Same prompt, same JSON schema, temperature 0, binary verdict.
2. Panel verdict = majority of the three verdicts. If a judge returns a parse error after one retry, the other two decide. If those two disagree, gemma4:12b's verdict (the one already validated) decides.
3. Validation: Cohen's κ of the panel against the 120 val labels, same floor κ ≥ 0.667. Report Fleiss' κ among the three judges and each judge's own κ.
4. Primary outcome: the panel verdict. gemma4:12b alone is a sensitivity analysis, so the existing validation remains in the thesis.

Cost: about 2 × 18,200 verdicts on the HPC, no new human labels, about 1 page (method half a page, validation table half a page).

**To say back:** "I'll use three judges from three model families, none from the generator's family, with a simple majority on correct/incorrect. With binary verdicts three judges always produce a majority. I validate the panel on the same 150 human labels, so the κ comparison stays like for like."

### 2. Other generators

**What the literature says.**

- **BERGEN** ran Llama2 7B and 70B, Llama3 8B, SOLAR 10.7B, Mixtral 8x7B and TinyLlama 1.1B with the same retrievers. "With increased retrieval quality, LLM performance improves across LLMs by a large margin" ([Rau et al., Findings of EMNLP 2024][bergen]).
  - The same paper: "neither model size nor performance without retrieval is generally indicative of the usefulness of adding retrieval", and "Llama2 7B with retrieval outperforms its biggest counterpart Llama2 70B without retrieval" ([HTML][bergen]).
- **The Power of Noise** tested Llama2-7B, Falcon-7B, Phi-2 and MPT-7B. Distracting documents hurt "across all LLMs, with accuracy deteriorating by more than 0.38". The effect of *random* documents depended on the LLM: MPT "showed an improvement in performance under all settings", while Falcon "did not exhibit an improvement" in the oracle setting ([Cuconasu et al., SIGIR 2024][cuconasu]).
- In short: the direction "better retrieval, better answers" holds across generators, but how a generator reacts to non-gold chunks differs. That is exactly what decides whether Hit@5 predicts correctness (inference).

**How it fits this design.**

- **It changes the design's one fixed factor.** CONTEXT.md defines the generator as "the single LLM that writes every answer, held constant across all conditions". A second generator makes it a second factor. The headroom, the paired tests and the correlations then exist once per generator.
- **Compute.** One more generator on the full main run is another 18,200 trials. Locally that is about 18 h of generation (3.5 s per trial) plus judging (computed from [trial-run.md](trial-run.md) finding 10); a 27B generator is slower, so it belongs on the HPC.
- **The hidden cost is the judge validation (inference).** The κ = 0.873 was measured on qwen3.5:9b's answers. Another generator writes longer or differently hedged answers, and the judge's leniency on partial answers may change. Per-condition correction needs about 20 labels per condition ([llm-judge-methodology.md](llm-judge-methodology.md)). A transfer check needs less: about 60 blind labels on the new generator's answers, stratified over conditions, with κ against the same floor.
- **Family constraint again.** No generator may share a family with any judge. A Qwen ladder (`qwen3.5` comes as 0.8b, 2b, 4b, 9b, 27b, 35b and 122b, [Ollama][ollama-qwen35]) keeps the families disjoint by construction. It also varies one thing, size, rather than family, training data and size at once. Llama-3.1-8B is excluded as a generator anyway (MIRAGE filtered its questions with it, `spec-v2.md` §4).
- **RepLiQA keeps No-Context low for any generator.** Its documents are fictional, so a larger generator should not "know" more answers (inference from the dataset design, [model-validation.md](model-validation.md)). Headroom stays comparable across generators.

**Pitfalls in the professor's version.** "Other generators" open-ended multiplies every later step (§ Interactions). Generators from Gemma, Llama or Mistral would collide with the judge panel's families.

**Recommendation: adopt in a reduced form.** Add qwen3.5:27b on RepLiQA over all 13 conditions as a robustness analysis, not as a second main result. Report three things: Hit@5 → correctness (P(correct | hit) vs P(correct | miss)), headroom, and Kendall's τ between the two generators' rankings of the embedding models. Label 60 of its trials blind to check the judge. Cost: about 9,100 trials on the HPC, 60 labels, 1.5 pages. MIRAGE and a third generator only if time is left.

**To say back:** "I'll add one larger generator from the same family, so judge and generator families stay disjoint, and test whether the retrieval-to-answer link and the model ranking survive. Beyond one, every generator multiplies the runs and needs its own judge check."

### 3. A 0–10 human scale

**What the literature says.**

- **Number of categories.** Preston & Colman had 149 people rate a store or restaurant on scales with 2 to 11 categories. The 2-, 3- and 4-point scales "performed relatively poorly", indices rose "up to about 7", "test-retest reliability tended to decrease for scales with more than 10 response categories", and respondents preferred the 10-point scale ([Acta Psychologica 2000][preston]).
  - That study rates attitudes, a continuous latent quantity. Whether a short answer states the reference's key fact is close to a yes/no fact. The finding does not transfer directly (inference).
- **Agreement on a graded scale.** For a 0–10 human score against a 0–10 judge score the statistic is an ICC. Shrout & Fleiss give "six different forms" and the choice depends on the design ([Psych. Bull. 1979][shrout]). Koo & Li count "10 forms", ask authors to state model, type and definition, and read the 95% CI against 0.5 / 0.75 / 0.9 as poor / moderate / good / excellent ([J. Chiropr. Med. 2016][koo]). Weighted κ is the alternative for ordinal labels (Cohen 1968, cited in [judging.md](judging.md)).
- **LLM judges on numeric scales.** G-Eval found "one digit usually dominates the distribution of the scores, such as 3 for a 1-5 scale". LLMs also "usually only output integer scores, even when the prompt explicitly requests decimal values". The fix weights each score by its token probability ([Liu et al., EMNLP 2023][geval]). Prometheus 2 uses "an integer between 1 and 5" with a written rubric per score and a reference answer ([Kim et al., EMNLP 2024][prometheus2]). I found no judge paper that uses 0–10 for reference-based QA correctness.

**How it fits this design.**

- **The primary outcome is binary by definition.** Correctness feeds Hit@5 → P(correct), the headroom share and the paired tests. A 0–10 human score needs a cut-off decided in advance (e.g. ≥ 6 = correct) to be compared with binary verdicts. The cut-off then carries the meaning, which is the same problem token metrics had in [judge-validation.md](judge-validation.md): their dev-tuned cut-offs did not transfer to val.
- **It invalidates the finished validation.** κ = 0.873 is binary and was pre-registered. Re-labelling the 150 trials on 0–10 means another full pass. Comparing like with like then also needs the judges on 0–10 and an ICC, which runs into G-Eval's clustering problem.
- **Where the information would help.** The disagreements are partial answers ([judge-validation.md](judge-validation.md), items 6, 42, 144, 9). A third option, "partially correct", captures that without 11 points. It maps to binary by the existing rule: partial counts as incorrect.

**Alternative reading: graded chunk relevance.** If the professor meant grading *chunks* 0–10 instead of gold/not gold, it would matter for nDCG, which was built for graded relevance ([Järvelin & Kekäläinen, ACM TOIS 2002][jarvelin]). With binary gold chunks and mostly one per question, MRR@5 and nDCG@5 carry the same rank information ([statistics.md](statistics.md) §1). Graded labels are the only way nDCG could differ from MRR. But it would mean grading many retrieved chunks per question across 11 retrievers by hand, and TREC-style practice uses 0–3, not 0–10 (UMBRELA, in [model-validation.md](model-validation.md)). For this thesis: name it as a limitation, do not do it.

**Pitfalls in the professor's version.** It mixes two scale types: graded human labels against binary verdicts. It discards a finished, pre-registered validation. Preston & Colman's optimum is about attitudes, not factual correctness.

**Recommendation: decline for the primary labels.** Optionally add "partially correct" as a third option for the ~100 No-Context labels still to make, and for a second annotator if one is found. Report how often partial occurs and how the judge treats it. Cost: none in time, 0–0.25 pages.

**To say back:** "Correctness against a short reference answer is close to a yes/no fact, and the whole analysis runs on that binary outcome. A 0–10 label would need a fixed cut-off back to binary and would throw away the finished validation, so I'll only add a 'partially correct' option to record the borderline cases."

### 4. How many embedding models

**What the source data says.** Counted at MTEB tag `2.24.14` and results commit `4961acc` (my scripts, method under Sources):

- MTEB's source defines 947 `ModelMeta` entries over all modalities ([mteb-src]).
- 215 embedding models have results for all 10 retrieval tasks of MTEB(eng, v2) ([mteb-bench], [mteb-results]). 194 of those are `open_weights=True`, and 113 of the 194 set `adapted_from`. MTEB defines that field as "Name of the model from which this model is adapted. For quantizations, fine-tunes, long doc extensions, etc." ([mteb-meta]). The most frequent sources across all text entries include bge-m3 (12), e5-mistral-7b-instruct (9) and Qwen3-Embedding-4B (8).
- So the pool is about 200, not 150, and more than half of it is derived from other members of the pool.

**What the literature says.**

- **Stability of a correlation.** Schönbrodt & Perugini define a corridor of stability around the true value. They find that "in typical scenarios the sample size should approach 250 for stable estimates" ([J. Res. Pers. 2013][schoenbrodt]; [open copy][schoenbrodt-oa]).
- **Optional stopping.** Simmons et al. show that "flexibility in data collection, analysis, and reporting dramatically increases actual false-positive rates" and propose disclosure requirements ([Psychological Science 2011][simmons]). Their first requirement concerns the stopping rule (wording under Not verified).

**How it fits this design.** The professor's "scores" can mean two things, and they behave very differently (inference, using the numbers above):

- **The trial-level relation**, e.g. the within-question correlation of Hit@5 with correctness. With 10 embedding models it already rests on 7,000 retriever trials per dataset (700 questions × 10). New embedding models add trials that behave like the old ones. This estimate will barely move, so a "stop when it stops changing" rule will stop after the first block. That says little.
- **The model-level relation**, e.g. "does MTEB rank predict the headroom share" or size vs answer quality (item 5). Here n is the number of embedding models. By Schönbrodt & Perugini's ~250, no number reachable here (10–40) gives a stable estimate. "No longer changing" would be noise.
- **Conditions are fixed, not sampled** ([statistics.md](statistics.md) §0). More embedding models make the roster broader, not a random sample. Generalising to "embedding models in general" would need a random sample of independent embedding models, which a pool with 113 derivatives is not.
- **Compute.** 10 more embedding models = 7,000 trials per dataset. Locally that is about 7 h of generation and 1.5 h of judging (computed); embedding 8B-class encoders needs the HPC GPU. Human labels: the judge never sees the condition, so its validation should transfer. Still, spot-check about 2 labels per new embedding model.

**Pitfalls in the professor's version.**

- Without a fixed score, tolerance and order it is optional stopping: you could stop exactly when the result looks good.
- A model order picked by hand or by leaderboard rank confounds "more models" with "stronger models".
- Fine-tunes of the same base model are not new evidence.

**Recommendation: adopt one pre-registered expansion block.** Protocol, fixed in the spec before running:

1. **Pool.** Open-weight, text-only embedding models with all 10 MTEB(eng, v2) retrieval results and known `n_parameters`, runnable in sentence-transformers.
2. **Deduplicate.** At most one embedding model per `adapted_from` base and per family already on the roster (Qwen3-Embedding-4B/8B count as the Qwen ladder, item 5).
3. **Stratify and order.** Bin the pool into terciles of mean MTEB(eng, v2) retrieval score × 3 size bands (< 100M, 100M–1B, > 1B parameters). Draw one per cell with a fixed seed: 9 embedding models, plus the 2 Qwen ladder steps. The order is fixed before any trial runs.
4. **Score and tolerance.** S = within-question correlation (rmcorr) of Hit@5 with the panel verdict on RepLiQA, all retriever conditions so far. Stop expanding if |S(20) − S(10)| < 0.03 *and* the 95% query-bootstrap CI of S(20) has a half-width < 0.05. Otherwise run at most one more block of 10, drawn the same way. 0.03 is my suggestion; any value works if it is fixed now.
5. **Report every block**, whatever the rule says.

Cost: about 7,000–14,000 trials per dataset on the HPC, few new labels, about 0.5–1 page.

**To say back:** "There are about 200 candidates with complete MTEB retrieval results, and more than half are derived from other candidates. I'll add one block of 10 picked by a fixed stratified rule, with the stopping criterion written down before I see results. Otherwise 'stop when it doesn't change' is optional stopping."

### 5. Size vs performance

**What the literature says.**

- **Scaling law for dense retrieval.** Fang et al. find that "performance of dense retrieval models follows a precise power-law scaling related to the model size and the number of annotations" ([SIGIR 2024][fang]). The evidence comes with two limits:
  - The models are BERT checkpoints from "0.5 million to 82 million non-embedding parameters", and ERNIE for Chinese. That is below most of the roster.
  - It is measured on contrastive log-likelihood, not on ranking metrics, because ranking metrics "are not sensitive to the changes of model outputs in many cases". The authors add that "similar contrastive entropy scores do not guarantee similar ranking performance" ([HTML][fang]).
- **GTR.** "Scaling up the size of the dual encoder model while keeping the bottleneck embedding size fixed" improves out-of-domain retrieval on BEIR ([Ni et al., EMNLP 2022][gtr]). It is the cleanest same-family ladder, but the gtr-t5 entries lack full MTEB(eng, v2) retrieval results in the results repository.
- **Qwen3-Embedding ladder.** On MTEB(eng, v2) Retrieval: 0.6B 61.83, 4B 68.46, 8B 69.44 ([model card][qwen3-card]; [report][qwen3emb]).
- **MTEB records the size** as `n_parameters`, "the total number of parameters in the model" ([mteb-meta]).

**What MTEB's own results show (computed).** Mean nDCG@10 over the 10 MTEB(eng, v2) retrieval tasks, against `n_parameters`, over the 183 open-weight embedding models with both:

- Spearman (log size, score) = 0.47, 95% bootstrap CI 0.35 to 0.58. This treats the embedding models as independent, which they are not.
- Median score: 0.450 below 100M parameters (n = 37), 0.493 at 100M–1B (n = 99), 0.570 above 1B (n = 47).
- The best entry has 596M parameters (Yuan-embedding-2.0-en, 0.707), ahead of the 7.6B Qwen3-Embedding-8B (0.694). Size explains part of the ranking, not most of it.

Same-family ladders (mean nDCG@10, MTEB(eng, v2) retrieval):

| family | small | base | large | larger |
|---|---|---|---|---|
| bge-en-v1.5 (33M / 109M / 335M) | 0.539 | 0.548 | 0.554 | |
| e5-v2 (33M / 109M / 335M) | 0.485 | 0.497 | 0.493 | |
| gte (33M / 109M / 335M) | 0.503 | 0.519 | 0.533 | |
| arctic-embed (23M xs / 33M s / 109M m / 335M l) | 0.527 | 0.549 | 0.575 | 0.590 |
| all-MiniLM (L6 23M / L12 33M) | 0.429 | 0.437 | | |
| Qwen3-Embedding (0.6B / 4B / 8B) | 0.618 | 0.685 | 0.694 | |

- Inside a family, a 10× larger encoder gains 0.01–0.07 nDCG@10. e5-large-v2 is *below* e5-base-v2, so a ladder is not even guaranteed to be monotone.
- Across the current roster (23M to 596M) Spearman is 0.66, but on n = 10 its CI is very wide (computed).

**How it fits this design.**

- **Size is confounded across families (inference).** It travels with training data, embedding dimension, maximum length (MiniLM-L12's 128 tokens, [trial-run.md](trial-run.md) finding 1) and release date. Only a same-family ladder holds most of that fixed.
- **The roster already has two ladders**: bge-small/base/large and MiniLM-L6/L12. Adding Qwen3-Embedding-4B and 8B makes a third that spans 0.6B to 8B. These two are the first entries of item 4's block.
- **The outcome to plot is answer correctness, not nDCG.** The trial run suggests answers depend almost only on whether a gold chunk reaches the top 5 ([trial-run.md](trial-run.md)). Size gains in nDCG@10 may then shrink further at the answer level (hypothesis to test, not a finding).

**Pitfalls in the professor's version.**

- A correlation over the roster has n = 10–20 and mixes families, so it is descriptive.
- `n_parameters` counts embedding-layer parameters too. MTEB separately records `n_embedding_parameters` and derives active parameters ([mteb-meta]).

**Recommendation: adopt in a modified form.** For each ladder (bge, MiniLM, Qwen3-Embedding), plot judge-correct share and headroom share against log₁₀ parameters, with query-bootstrap CIs. Test adjacent steps with the existing paired test and SESOI 0.05 (`spec-v2.md` §9). Add one descriptive scatter of all roster embedding models (size vs correctness, coloured by family) with Spearman and an explicit "descriptive, n = …". Cost: 2 embedding models, about 2,800 trials (2 × 700 × 2 datasets), about 1 page.

**To say back:** "Across MTEB, larger embedding models score higher on retrieval, but only moderately (Spearman about 0.47 over 183 open models), and size travels with training data and architecture. I'll answer it within families, bge small→large and Qwen3-Embedding 0.6B→8B, measured on answer correctness, not on retrieval scores."

### 6. Visualising the embeddings

**What the literature says.**

- **UMAP** "arguably preserves more of the global structure" than t-SNE "with superior run time performance" ([McInnes et al. 2018][umap]).
- **t-SNE can mislead.** Wattenberg, Viégas and Johnson show that hyperparameters matter, cluster sizes in a t-SNE plot "mean nothing", distances between clusters "might not mean anything", random noise can look clustered, and one plot is often not enough ([Distill 2016][distill]).
- **Projecting to 2D distorts.** Chari & Pachter show that "extreme dimension reduction, from hundreds or thousands of dimensions to 2, inevitably induces significant distortion". In their field such embeddings are "counter-productive for exploratory, biological analyses" ([PLOS Comput. Biol. 2023][chari]).
- **CKA compares embedding spaces directly.** Linear CKA = ‖YᵀX‖²_F / (‖XᵀX‖_F ‖YᵀY‖_F) on column-centred matrices. It is invariant to orthogonal transformation and isotropic scaling, works when X and Y have different widths, and needs no matrix decomposition ([Kornblith et al., ICML 2019][cka]). Caspari et al. used CKA on 19 embedding models for RAG and found near-identical bge-large, UAE and mxbai embeddings ([similar-papers.md](similar-papers.md) #9).
- **Embedding spaces are anisotropic.** Contextual representations "are not isotropic in any layer" ([Ethayarajh, EMNLP 2019][ethayarajh]). That study is about word representations from BERT, ELMo and GPT-2, not sentence encoders. For sentence encoders, SimCSE's contrastive objective "regularizes pre-trained embeddings' anisotropic space to be more uniform" ([Gao et al., EMNLP 2021][simcse]). Raw cosine values therefore mean different things in different embedding models; ranks are comparable, scores are not (inference).

**How it fits this design.**

- **A UMAP of 15,700 RepLiQA chunks would mostly show topic and document clusters (inference).** It would not show which embedding model leads to correct answers, and it cannot be compared across embedding models: each projection has its own random layout and hyperparameters.
- **CKA answers a question the thesis has.** Are the 10 embedding models 10 different retrievers, or a few clusters? That bears on item 4 (non-independent models) and on how much within-question variation the correlations have. The corpus vectors are cached, so this costs minutes.

**Pitfalls in the professor's version.** A 2D picture is easy to over-read. It is an illustration, not a result, and the caption has to say so.

**Recommendation: adopt in a modified form.**

1. **Evidence figure.** Linear CKA between all embedding-model pairs on a seeded sample of 5,000 RepLiQA chunks, as a heatmap. Next to it, the mean top-5 overlap (Jaccard) per pair, and per pair the share of questions where both embedding models get the same verdict. If CKA groups embedding models that also behave alike in answers, that is a finding.
2. **Illustration (optional).** For 1–2 example questions, a UMAP of the question, its gold chunk and its top-20 chunks under a weak (minilm-l6) and a strong (qwen3-0.6b) embedding model. Captioned as an illustration; fixed seed and hyperparameters reported.

Cost: hours, no new trials, 0.5–1 page (one figure each).

**To say back:** "A 2D projection distorts distances, so I'll use it only as an illustration for a sample question. To actually compare the embedding models' spaces I'll use CKA, which works across different dimensions, and set it next to how often the models retrieve the same chunks and lead to the same verdicts."

## Ranking by value for cost

| rank | item | value for the thesis | cost | pages |
|---|---|---|---|---|
| 1 | Judge panel (binary majority) | strengthens the outcome every result depends on | HPC compute, no new labels | ~1 |
| 2 | Size ladders (adds Qwen3-Embedding-4B/8B) | answers a natural question cleanly; reuses the roster | 2 embedding models | ~1 |
| 3 | One more generator (qwen3.5:27b, RepLiQA) | tests whether the main claim depends on the generator | ~9,100 trials + ~60 labels | ~1.5 |
| 4 | CKA heatmap (+ optional UMAP) | shows how distinct the roster is; supports items 4 and 5 | hours | 0.5–1 |
| 5 | One pre-registered block of 10 embedding models | broadens the roster; helps model-level claims little | 7,000–14,000 trials per dataset | 0.5–1 |
| 6 | 0–10 human scale | low; breaks the finished validation | re-labelling | 0–0.25 |

Items 1–4 add about 4–4.5 pages. That fits only if it replaces material, for example by shortening related work (6–8 pages planned) or the results' MIRAGE section.

## How the items interact

- **Runs multiply.** Trials = generators × (embedding models + 3) × 700 × datasets, and verdicts = trials × judges. Today: 1 × 13 × 700 × 2 = 18,200 trials and verdicts. With 2 generators, 20 embedding models and 3 judges on both datasets: 64,400 trials and 193,200 verdicts (computed). The reduced plan above (second generator on RepLiQA only, one block of 10 plus 2 ladder steps) keeps this near 1 × 25 × 700 × 2 + 1 × 13 × 700 = 44,100 trials.
- **Human labels dilute.** The validation sample is spread over conditions: today about 9 per condition in a 120-trial set over 13 conditions ([llm-judge-methodology.md](llm-judge-methodology.md)). More embedding models and a second generator mean fewer labels per condition, unless labels grow with them. Per-condition PPI correction needs about 20 per condition. Do not promise per-condition corrected estimates for the new conditions.
- **Families must stay disjoint.** Judges ∩ generators = ∅ by family. A Qwen generator ladder plus Gemma/Llama/Mistral judges satisfies this. Adding a Gemma or Llama generator would break it.
- **Scales must match.** A 0–10 human label against binary verdicts needs a pre-registered cut-off. A 0–10 judge panel needs the median rule and an ICC instead of κ. Keeping everything binary avoids both. That is the main reason to decline item 3 while adopting item 1.
- **Items 4, 5 and 6 share their data.** The Qwen ladder steps are the first members of the expansion block. The CKA heatmap shows whether the added embedding models are new or near-duplicates. Run the CKA on the candidate block *before* the trials: it costs only embedding time and can replace a near-duplicate before generation is spent on it.
- **The stopping rule depends on the judge.** Item 4's score S uses the panel verdict, so item 1 must be fixed first.

## Open questions

- Will the HPC run Ollama, or would generation and judging move to vLLM or llama.cpp? Determinism and the recorded model digests depend on that ([local-llm.md](local-llm.md)).
- Is a second annotator available for about 50 val trials? It would give the human-to-human ceiling that the panel's κ should be compared with.
- Does the professor want generalisation to "embedding models in general"? If so, no roster reachable here supports it, and the thesis should say so explicitly.
- Which `mistral` and `llama` judge tags pass the 30-trial dev check? That is cheap to test first.

### Not verified from a primary source

- Whether Verga et al. (PoLL) appeared in a peer-reviewed venue. Only the arXiv version was found.
- The exact wording of Simmons et al.'s stopping-rule requirement ("Authors must decide the rule for terminating data collection before data collection begins…"). The journal page returned 403; only the abstract was read, via Europe PMC.
- The volume and issue of Schönbrodt & Perugini (J. Res. Pers. 47, 609–612). The publisher page returned 403. The abstract was read on the authors' LMU repository page; the abstract text was not quoted from the PDF.
- Whether `gpt-oss` can run with reasoning fully off. The Ollama page only says effort can be set "low, medium, high".
- Speed of the 24–70B judges and the 27B generator on the HPC. Nothing was measured.
- Whether labelling on 0–10 takes longer than binary labelling. No primary source was found.
- The MTEB leaderboard UI count. The 215 / 194 / 113 figures come from the results repository and the MTEB source, not from the leaderboard page, which may apply other filters.

## Sources

[poll]: https://arxiv.org/abs/2404.18796
[poll-html]: https://arxiv.org/html/2404.18796
[selfcons]: https://arxiv.org/abs/2203.11171
[goel]: https://proceedings.mlr.press/v267/goel25b.html
[fleiss]: https://doi.org/10.1037/h0031619
[bergen]: https://arxiv.org/abs/2407.01102
[cuconasu]: https://arxiv.org/abs/2401.14887
[preston]: https://doi.org/10.1016/S0001-6918(99)00050-5
[shrout]: https://doi.org/10.1037/0033-2909.86.2.420
[koo]: https://pmc.ncbi.nlm.nih.gov/articles/PMC4913118/
[geval]: https://aclanthology.org/2023.emnlp-main.153/
[prometheus2]: https://arxiv.org/abs/2405.01535
[jarvelin]: https://doi.org/10.1145/582415.582418
[schoenbrodt]: https://doi.org/10.1016/j.jrp.2013.05.009
[schoenbrodt-oa]: https://epub.ub.uni-muenchen.de/17968
[simmons]: https://doi.org/10.1177/0956797611417632
[fang]: https://arxiv.org/abs/2403.18684
[gtr]: https://aclanthology.org/2022.emnlp-main.669/
[qwen3emb]: https://arxiv.org/abs/2506.05176
[qwen3-card]: https://huggingface.co/Qwen/Qwen3-Embedding-8B
[mteb-src]: https://github.com/embeddings-benchmark/mteb/tree/2.24.14/mteb/models/model_implementations
[mteb-meta]: https://github.com/embeddings-benchmark/mteb/blob/2.24.14/mteb/models/model_meta.py
[mteb-bench]: https://github.com/embeddings-benchmark/mteb/blob/2.24.14/mteb/benchmarks/benchmarks/benchmarks.py
[mteb-results]: https://github.com/embeddings-benchmark/results/tree/4961acce83563ada03dfbe8a7fb52fe0ce46c027
[umap]: https://arxiv.org/abs/1802.03426
[distill]: https://distill.pub/2016/misread-tsne/
[chari]: https://doi.org/10.1371/journal.pcbi.1011288
[cka]: https://arxiv.org/abs/1905.00414
[ethayarajh]: https://aclanthology.org/D19-1006/
[simcse]: https://arxiv.org/abs/2104.08821
[ollama-qwen35]: https://ollama.com/library/qwen3.5
[ollama-gemma4]: https://ollama.com/library/gemma4
[ollama-gptoss]: https://ollama.com/library/gpt-oss
[ollama-llama33]: https://ollama.com/library/llama3.3
[ollama-mistral]: https://ollama.com/library/mistral-small3.2

- Verga et al. Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models. arXiv 2404.18796, 2024.
- Wang et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR 2023.
- Goel et al. Great Models Think Alike and this Undermines AI Oversight. ICML 2025, PMLR 267:19621–19678.
- Fleiss. Measuring nominal scale agreement among many raters. Psychological Bulletin 76, 378–382, 1971.
- Rau et al. BERGEN: A Benchmarking Library for Retrieval-Augmented Generation. Findings of EMNLP 2024.
- Cuconasu et al. The Power of Noise: Redefining Retrieval for RAG Systems. SIGIR 2024.
- Preston, Colman. Optimal number of response categories in rating scales. Acta Psychologica 104, 1–15, 2000.
- Shrout, Fleiss. Intraclass correlations: uses in assessing rater reliability. Psychological Bulletin 86, 420–428, 1979.
- Koo, Li. A Guideline of Selecting and Reporting Intraclass Correlation Coefficients for Reliability Research. Journal of Chiropractic Medicine 15, 155–163, 2016.
- Liu et al. G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment. EMNLP 2023.
- Kim et al. Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models. EMNLP 2024.
- Järvelin, Kekäläinen. Cumulated gain-based evaluation of IR techniques. ACM TOIS 20, 422–446, 2002.
- Schönbrodt, Perugini. At what sample size do correlations stabilize? Journal of Research in Personality, 2013.
- Simmons, Nelson, Simonsohn. False-Positive Psychology. Psychological Science 22, 1359–1366, 2011.
- Fang et al. Scaling Laws for Dense Retrieval. SIGIR 2024.
- Ni et al. Large Dual Encoders Are Generalizable Retrievers. EMNLP 2022.
- Zhang et al. Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models. arXiv 2506.05176, 2025.
- McInnes, Healy, Melville. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv 1802.03426, 2018.
- Wattenberg, Viégas, Johnson. How to Use t-SNE Effectively. Distill, 2016.
- Chari, Pachter. The specious art of single-cell genomics. PLOS Computational Biology, 2023.
- Kornblith, Norouzi, Lee, Hinton. Similarity of Neural Network Representations Revisited. ICML 2019.
- Ethayarajh. How Contextual are Contextualized Word Representations? EMNLP-IJCNLP 2019.
- Gao, Yao, Chen. SimCSE: Simple Contrastive Learning of Sentence Embeddings. EMNLP 2021.

**How the MTEB numbers were computed.**

- I sparse-cloned `embeddings-benchmark/mteb` at tag `2.24.14` (commit `8c783ac`) and parsed every `ModelMeta(...)` block for `name`, `n_parameters`, `modalities`, `open_weights` and `adapted_from`.
- I cloned `embeddings-benchmark/results` at `4961acc` and kept the embedding models with result files for all 10 retrieval tasks of MTEB(eng, v2): ArguAna, CQADupstackGamingRetrieval, CQADupstackUnixRetrieval, ClimateFEVERHardNegatives, FEVERHardNegatives, FiQA2018, HotpotQAHardNegatives, SCIDOCS, TRECCOVID, Touche2020Retrieval.v3.
- The score is the mean of each task's `main_score` (nDCG@10) on the test split, pooled across result revisions.
- The bootstrap resamples embedding models 2,000 times with seed 0.
- The scripts were throwaway and are not in the repository. Re-running these steps reproduces the numbers.
- Update 2026-10-18: `docs/research/roster-block/draw.py` now reruns these counts. It reproduces 215 and 194 but gives 111 for `adapted_from` and Spearman 0.51 over its pool of 183; [spec-amendments.md](../spec-amendments.md) §4.1 explains the difference.
