# Retrieval Arena

An experiment harness that tests how well retrieval metrics predict the quality of the answers a RAG pipeline generates. It backs the bachelor thesis "Prädiktive Validität von Retrieval-Metriken in RAG-Pipelines"; German thesis terms are given in parentheses.

The thesis text uses one word per concept. The bold term is that word; the words under _Avoid_ either name a different concept or are not used at all.

## Language

### Conditions

**Condition** (Bedingung):
One way of supplying the generator with context for a query. Every condition is either a retriever condition or an anchor condition.
_Avoid_: setup, variant, model

**Retriever**:
An embedding model or BM25. Wider than "embedding model", because it includes BM25.
_Avoid_: retrieval system, retrieval stack (these name the whole pipelines of prior work)

**Retriever condition**:
A condition whose context is the top-ranked chunks returned by a retriever: an embedding model (dense) or BM25 (lexical).

**Embedding model** (Embedding-Modell):
An open-source dense encoder under comparison; the choice of embedding model is the experiment's only independent variable. Bare "model" is allowed inside a passage about the roster of embedding models, but not where a generator or judge is nearby.
_Avoid_: encoder

**BM25**:
The lexical retriever condition: a reference point for the embedding models, not a candidate among them. (Lexikalischer Vergleichswert)

**Hybrid retrieval** (hybrides Ranking):
BM25 and one embedding model fused by reciprocal rank fusion from their stored rankings. Not a condition: no generator answers from it, so it reports retrieval metrics only, descriptively.
_Avoid_: hybrid condition, hybrid retriever, hybrid ranking

**Anchor condition** (Kontrollbedingung):
A condition that fixes one end of the accuracy scale instead of competing on it: Oracle or No-Context. "Anchor" for short.
_Avoid_: baseline, control

**Oracle**:
The anchor condition whose context is exactly the gold chunks; the upper end of accuracy. (Obere Schranke)
_Avoid_: upper bound ("bound" is the end of an interval)

**No-Context**:
The anchor condition that gives the generator no context at all; the lower end of accuracy, reflecting what the generator already knows. (Untere Schranke)
_Avoid_: lower bound

### Roles

**Generator** (generierendes LLM):
One of three LLMs that write answers. Each generator answers every trial on its own; generators are never mixed within an analysis.
_Avoid_: model, LLM

**Judge** (Judge-LLM):
One of the three LLMs of the panel; each votes correct or incorrect on a generated answer, with the same prompt. The first two judges vote on every generated answer, the last only where its vote is needed (see Panel).
_Avoid_: model, grader, evaluator

**Rater**:
One of the humans who label trials for judge validation.
_Avoid_: annotator (the people who annotated the datasets), coder

**What the generator already knows**:
The answers a generator can give without context, from its training data or by guessing.
_Avoid_: parametric knowledge, own knowledge, what it learned in training, from memory. "Memorised" is a different concept: having seen RepLiQA itself.

### Data

**Dataset** (Datensatz):
A ready-made annotated QA collection: queries, their reference answers, their annotated chunks, and the corpus.
_Avoid_: collection, benchmark

**Query**:
One item of a dataset: its question, its reference answer or answers, and its gold chunks.
_Avoid_: question (that is the query's text)

**Question**:
The text of a query, which the retriever, the generator and the judges receive. A research question is always named "main question", "sub-question" or "research question".

**Corpus** (Korpus):
The one shared set of chunks that every retriever condition searches, for every query.
_Avoid_: dataset, documents, knowledge base

**Chunk**:
A piece of a document in the corpus; the unit a retriever ranks and the generator reads.
_Avoid_: passage (kept only for prior work's unit and the opening sentence of Chapter 1), window, document (the text before chunking)

**Annotated chunk**:
A chunk the dataset marks for a query: on RepLiQA the windows that cover the answer paragraph, on MIRAGE the chunks marked as supporting. The candidates for gold chunks.

**Gold chunk** (Gold-Chunk):
A chunk that contains a query's reference answer: of the annotated chunks, those holding at least half of the answer's content words, or the best one if none does. It is the Oracle's context and the relevance label for retrieval metrics. A query may have more than one. From Chapter 3 on, a chunk that counts for retrieval metrics is "gold", not "relevant".
_Avoid_: ground truth, gold document, positive, relevant chunk

**Gold rule**:
The rule above that turns annotated chunks into gold chunks (θ = 0.5).

**Alternative gold rule**:
A sensitivity variant of the gold rule: θ = 0.6, the datasets' original annotated chunks, or (MIRAGE only) every retrieved chunk that contains the answer.
_Avoid_: sensitivity label, answer-containment label

**Reference answer** (Referenzantwort):
The annotated correct answer to a query, against which answer correctness is judged.
_Avoid_: ground truth, gold answer, expected output

**Test run**:
The run on the exploration set that fixed the gold rule, the estimands, the tests and the judge prompt before the main run.
_Avoid_: trial run, pilot, bare "the run"

**Main run**:
The run of the pre-registered design on all queries, whose confirmation set answers the main question.
_Avoid_: bare "the run"

**Exploration set**:
The 150 queries of a dataset that the test run used, marked by the `exploration` flag in the query sample.
_Avoid_: pilot

**Confirmation set**:
The other 850 queries of a dataset; the main question and the metric comparison are answered on them.
_Avoid_: test set, holdout

### Measurement

**Trial**:
One query run under one condition by one generator: the retrieved chunks, the generated answer, and every score attached to them; the unit of analysis. For an embedding model this is the exposé's "Anfrage-Modell-Paar".
_Avoid_: run, sample, query-model pair

**Retrieval metric** (Retrieval-Metrik):
A score of a trial's ranked chunks against the gold chunks: Hit@k, MRR@k, nDCG@k or Recall@k.
_Avoid_: Hit Rate@k, NDCG@k

**Generation metric** (Generierungsmetrik):
A score of a trial's generated answer, as opposed to its retrieved chunks. Token recall and ROUGE-L are the ones that need no judge.

**Correctness**:
Whether one generated answer is correct; the binary outcome of a trial, given by its verdict. "Answer correctness" where the term is introduced.

**Accuracy**, $A$:
The share of correct answers over a set of trials.
_Avoid_: share of correct answers (after the definition), correctness rate, answer quality, retrieval accuracy

**Answer quality** (Antwortqualität):
How good a generated answer is in general, whatever the measure. Used for the outcome measures of prior work and in the opening of the thesis; this thesis's own outcome is accuracy.

**Headroom** (erreichbare Antwortqualität), $H$:
Oracle accuracy minus No-Context accuracy over a set of queries: the part of accuracy that context can deliver at all.

**Headroom share**, $C_c$:
The fraction of the headroom a condition closes, measured from No-Context towards Oracle.

**Gap**, $G$:
The largest minus the smallest headroom share over the embedding models; the answer to sub-question 1.
_Avoid_: spread. Not for $A_\text{Best} - A_\text{Worst}$ in percentage points, which is "the difference between the best and the worst model".

### Analysis

**Difference**:
A difference in accuracy between two conditions or groups of trials, in percentage points.
_Avoid_: gap (reserved for $G$), points (write "percentage points")

**Effect of a hit**, $\beta_W$:
The within-query difference in accuracy between trials with and without a gold chunk in the top five, weighted over queries. An association, not a causal effect.

**Query-adjusted accuracy**:
Accuracy per rank of the first gold chunk (1 to 5, or a miss), estimated with query fixed effects; the basis of sub-question 2.
_Avoid_: level, level means

**SESOI**:
The smallest effect size of interest, 0.05 in accuracy (five percentage points). Spelled out once at its definition.
_Avoid_: bound, margin, threshold, smallest effect of interest

**Counts as real**:
An estimate whose 95% interval lies above 0.
_Avoid_: detected, significant

**Relevant**:
An estimate whose 95% interval lies above the SESOI. Not used for chunks from Chapter 3 on (see Gold chunk).
_Avoid_: meaningful, practically important

**Reading**:
The result of setting an interval against a fixed rule: below, above or inconclusive against the SESOI; better, worse, equivalent or inconclusive for an AUC difference; confirmed, contradicted or inconclusive for the replication prediction.
_Avoid_: verdict (the panel's call on one trial)

**Bound**:
One end of an interval ("its lower bound").
_Avoid_: limit, end

**Margin**:
Only the ±0.02 equivalence margin for AUC differences, and inside quotes from sources.

**Stability check**:
The check whether a further block of embedding models moves the within-query correlation of Hit@5 with the verdict by 0.03 or more; reported, but it decides nothing.

**Test of the main question, first check, second check**:
The test of the main question is $\beta_W$. The first check compares other metrics with Hit@5 by within-query AUC. The second check is the replication prediction.

**Replication prediction**:
The one directional prediction of the analysis plan: $\beta_W$ is smaller on MIRAGE than on RepLiQA.

### Judge validation

**Panel** (Judge-Panel):
The three judges, from three families apart from every generator's, whose valid votes decide each verdict by majority. On confirmation queries the last judge is asked only where the first two disagree or one of their votes is invalid, since otherwise it cannot change the verdict; on exploration queries all three vote. The first judge breaks a tie between two valid votes. Trusted through judge validation.
_Avoid_: jury, ensemble

**Vote**:
One judge's correct-or-incorrect call on one generated answer.

**Verdict**:
The panel's correct-or-incorrect call on one trial's generated answer, against the reference answer. A trial whose judges give too few valid votes has none and drops out of the analysis.
_Avoid_: judge answer, judge score, grade, judgement, label

**Human label**:
A rater's correct-or-incorrect call on one trial's generated answer, made blind to the condition and the verdict.
_Avoid_: ground truth, gold label, annotation

**Human majority**:
The human label most raters gave on one trial of the label sample. It is the reference for judge validation.
_Avoid_: consensus label, gold label

**Validation trials**:
The 120 trials of the label sample, 40 per generator, on which the panel is validated; the other 30 are development trials.
_Avoid_: held-out answers

**Pass mark**:
α ≥ 0.667, the agreement the panel must reach against the human majority.
_Avoid_: threshold

**Judge validation**:
Comparing verdicts with human labels on a stratified sample of trials. If agreement, measured as Krippendorff's α, reaches the pass mark fixed in advance (0.667), the verdicts stand in for human labels on every trial, and the measured disagreement is an error every result carries.
_Avoid_: judge agreement, judge evaluation
