# How does the harness validate embedding models, and how does that answer the thesis question?

Researched 2026-10-07 on branch `develop` (commit 8ccc037). Sources are the exposé PDF in the thesis folder, the `arena/` package, `notebooks/analysis.ipynb`, and the docs under `docs/`. Five parallel readers each covered one slice. The central claims were then spot-checked against the source. Nothing was run except an in-memory rebuild of the RepLiQA gold labels.

## Question

How does the project validate the embedding models, and how does that validation connect to the thesis research question?

## Answer

The models are not ranked by retrieval scores. Each model retrieves k=5 chunks. A fixed generator (qwen3.5:9b, T=0) answers from those chunks, and a judge from a different model family (gemma4:12b) marks each answer correct or incorrect against the reference answer. The models are compared on this correctness rate with paired tests at the query level. The retrieval metrics (Hit, MRR, nDCG @5) are treated as predictors, and the harness tests how well each one predicts correctness. That predictive test is the exposé's add-on question ("which metric correlates most with generation quality"). The model comparison, measured as each model's share of the gap between No-Context and Oracle, answers the core question ("how does the embedding model choice affect the output").

When this note was written (2026-10-07), none of this had run. On 2026-10-08 a 150-question trial ran end to end. [trial-run.md](trial-run.md) shows every step above with real numbers and confirms gaps 3, 4 and 5 by measurement. The main run in `data/main/` has still not started.

## Mapping

| Exposé question part | Current framing | Measurement | Code | Status |
|---|---|---|---|---|
| Core: "Wie beeinflusst die Wahl des Embedding-Modells ... die generierte Ausgabe?" (p.2) | TF1: headroom share per model (`evaluation-design.md:12`) | Judge correctness per trial; per-model share of the No-Context to Oracle gap; best-minus-worst spread | `stats.py:96-137` | Implemented, not run |
| Same, "is model A better than B?" | Pairwise model comparison | Sign-flip permutation test on per-query differences (10k), bootstrap CIs, Holm over 45 pairs, equivalence verdicts at SESOI 0.05 | `stats.py:142-180` | Implemented, underpowered (see gaps) |
| Add-on: "welche dieser Metriken die höchste Korrelation mit der finalen Generierungsqualität aufweist" (p.2) | Main question HF: predictive validity of Hit/MRR/nDCG (`evaluation-design.md:12`) | Pooled Pearson r, Kendall τ-b, within-query (repeated-measures) r, within/between slopes, R², ICC; ΔR² between metrics | `stats.py:209-256` | Implemented, not run |
| (not in exposé) | TF2: saturation point | Answer quality by first-gold rank; lowest rank equivalent to rank 1 | `stats.py:282-330` | Implemented, rule differs from plan |
| Precondition: the judge is trustworthy | Judge validation | 30 dev + 120 val human labels, blind to condition; Cohen's κ with bootstrap CI against 0.667; test-retest | `annotate.py:21-170` | Implemented, not run |

## How the pieces fit

1. **Retrieval.** Ten sentence-transformers models plus BM25 run exact dot-product search over the full corpus (`config.py:49-62`, `retrieve.py:53-73`). Oracle (gold chunks) and No-Context (no chunks) are the two anchors. The data is a seeded sample of 700 queries from RepLiQA (primary, uncontaminated) and from MIRAGE (replication) (`config.py:15-16`, `spec.md:13-26`). The gold labels for RepLiQA come from a token-coverage heuristic (`datasets.py:29-50`).
2. **Generation.** Only the retrieved context changes between conditions (`generate.py:27-53`).
3. **Scoring.** The primary outcome is the judge's binary verdict. The judge sees the question, the reference answer, and the candidate answer, but not the context or the condition (`prompts.py:23-36`). Exact match, ROUGE-L, token recall, and semantic similarity are also computed (`metrics.py:110-117`). Faithfulness and relevancy are judged on a sample of 1 in 5 queries (`judge.py:47-49`).
4. **Analysis.** Every interval comes from a query-level cluster bootstrap, because trials are nested in queries (`statistics.md`, `stats.py:50-53`).

## Gaps and contradictions

These are ordered by how much they affect the thesis claims.

1. **The question was reframed.** The exposé's add-on question became the main question, and the embedding-model choice dropped to sub-question TF1 (`evaluation-design.md:7-14`). That doc discloses this and maps the parts back in section 5.4. `CONTEXT.md` and `spec.md` never state the exposé's question, and `README.md:9` still describes the old "10 models × 10 metrics" setup. The exposé PDF has not been updated.
2. **The sample is too small for the planned test.** With Holm over 45 pairs at SESOI 0.05, the docs' own estimate needs about 1,083 to 1,493 queries (`evaluation-design.md:129`). The spec fixes 700 (`spec.md:26`). The recommended re-estimate of σ_d before the main run is not a step in `RUNNING.md`.
3. **Three models see truncated chunks.** The spec says max length 512 (`spec.md:34`), but the code only lowers lengths and never raises them (`retrieve.py:38-39`). As a result, all-MiniLM-L12 stays at 128 tokens, all-MiniLM-L6 at 256, and mpnet at 384. The median RepLiQA chunk is about 318 tokens. In 56% of the sampled gold chunks the answer starts after token 128. This mixes chunk truncation into the model comparison.
4. **The judge-reliability input is the wrong quantity.** Test-retest repeats the call with the same T=0 and seed 42 (`judge.py:54`, `config.py:27`), and it reports the share of identical verdicts (`annotate.py:146`). That share will be close to 1, so the planned correction for attenuation (`evaluation-design.md:88,171`) will do almost nothing. It also ignores the judge's disagreement with humans.
5. **Gold-chunk multiplicity is overstated.** The docs say 1.7 gold chunks per query (`spec.md:20`, `metrics.py:4`). Rebuilding the labels gives about 1.2, and about 20% of queries have more than one gold chunk. MRR and nDCG will be close to Hit for most queries, which weakens the "which metric predicts best" comparison.
6. **Promised analyses are missing from the code:**
   - bootstrap CIs for Kendall τ-b and for P(correct|hit) − P(correct|miss) (`evaluation-design.md:146`; these are point estimates only in `stats.py:219,232`)
   - MixedLM and marginal R² (`evaluation-design.md:156,163`)
   - BCa intervals (the code uses percentile intervals and says so in `stats.py:9-10`)
   - judge bias probes (`evaluation-design.md:85`)
   - the lexical-overlap covariate and the MTEB rank comparison (`evaluation-design.md:173-174`, `model-validation.md:176,181`)
   - the cross-dataset sign-agreement rule (`evaluation-design.md:117,236`)
7. **The validation set is reused for revision.** The judge prompt is revised based on the val κ and then re-checked on the same val set (`spec.md:102-107`, `RUNNING.md:82-85`).
8. **Stale docs:**
   - `model-validation.md` lists models that are no longer in the roster.
   - `judging.md` and `local-llm.md` describe the old LangChain.js setup.
   - `evaluation-design.md:279-285` still lists decisions that are already fixed.
   - `README.md:81-97` and `notebooks/analysis.ipynb` still presented the old web app's runs as thesis experiments.
9. **The old web app's results in `data/runs/` are not evidence.** In its pipeline, the "generator" returned the first retrieved document word for word (`backend/rag/generator.py:18-22`). The judge was SmolLM2-135M. The "k=3" run mostly used cached top-5 results (`backend/rag/vector_cache.py:20-23`).

## Run state

No run of the harness exists. Every step in `RUNNING.md` (steps 0 to 5) is still to do. Ollama has only `qwen3.5:9b`, and `gemma4:12b` must be pulled before `check` passes (`cli.py:44-53`). The 51 harness tests are not in CI, because CI runs only on `main` and lints only `backend/` (`.github/workflows/ci.yml:3-20`).
