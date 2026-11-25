# Retrieval Arena

An experiment harness that tests how well retrieval metrics predict the quality of the answers a RAG pipeline generates. It backs the bachelor thesis "Prädiktive Validität von Retrieval-Metriken in RAG-Pipelines"; German thesis terms are given in parentheses.

## Language

### Conditions

**Condition** (Bedingung):
One way of supplying the generator with context for a query. Every condition is either a retriever condition or an anchor condition.
_Avoid_: setup, variant, model

**Retriever condition**:
A condition whose context is the top-ranked chunks returned by a retriever: an embedding model (dense) or BM25 (lexical).

**Embedding model** (Embedding-Modell):
An open-source dense encoder under comparison; the choice of embedding model is the experiment's only independent variable.
_Avoid_: model, encoder

**BM25**:
The lexical retriever condition: a reference point for the embedding models, not a candidate among them. (Lexikalischer Vergleichswert)

**Hybrid ranking** (hybrides Ranking):
BM25 and one embedding model fused by reciprocal rank fusion from their stored rankings. Not a condition: no generator answers from it, so it reports retrieval metrics only, descriptively.
_Avoid_: hybrid condition, hybrid retriever

**Anchor condition** (Kontrollbedingung):
A condition that fixes one end of the answer quality scale instead of competing on it: Oracle or No-Context.
_Avoid_: baseline, control

**Oracle**:
The anchor condition whose context is exactly the gold chunk; the upper bound of answer quality. (Obere Schranke)

**No-Context**:
The anchor condition that gives the generator no context at all; the lower bound of answer quality, reflecting what the generator already knows. (Untere Schranke)

### Roles

**Generator** (generierendes LLM):
One of three LLMs that write answers. Each generator answers every trial on its own; generators are never mixed within an analysis.
_Avoid_: model, LLM

**Judge** (Judge-LLM):
One of the three LLMs of the panel; each votes correct or incorrect on a generated answer, with the same prompt. The first two judges vote on every generated answer, the last only where its vote is needed (see Panel).
_Avoid_: model, grader, evaluator

### Data

**Dataset** (Datensatz):
A ready-made annotated QA collection: queries, their reference answers, their gold chunks, and the corpus.
_Avoid_: collection, benchmark

**Corpus** (Korpus):
The one shared set of chunks that every retriever condition searches, for every query.
_Avoid_: dataset, documents, knowledge base

**Gold chunk** (Gold-Chunk):
A chunk that contains a query's reference answer: of the chunks the dataset annotates for the query, those holding at least half of the answer's content words, or the best one if none does. It is the Oracle's context and the relevance label for retrieval metrics. A query may have more than one.
_Avoid_: ground truth, gold document, positive

**Reference answer** (Referenzantwort):
The annotated correct answer to a query, against which answer correctness is judged.
_Avoid_: ground truth, gold answer, expected output

**Exploration set**:
The 150 queries of a dataset that the trial run used, marked by the `exploration` flag in the query sample.
_Avoid_: pilot

**Confirmation set**:
The other 850 queries of a dataset; the main question and the metric comparison are answered on them.
_Avoid_: test set, holdout

### Measurement

**Trial**:
One query run under one condition by one generator: the retrieved chunks, the generated answer, and every score attached to them; the unit of analysis. For an embedding model this is the exposé's "Anfrage-Modell-Paar".
_Avoid_: run, sample, query-model pair

**Retrieval metric** (Retrieval-Metrik):
A score of a trial's ranked chunks against the gold chunk, such as Hit Rate@k, MRR@k or NDCG@k.

**Generation metric** (Generierungsmetrik):
A score of a trial's generated answer, as opposed to its retrieved chunks.

**Answer quality** (Antwortqualität):
How good a generated answer is, as expressed by the generation metrics.

**Headroom** (erreichbare Antwortqualität):
Oracle answer quality minus No-Context answer quality over a set of queries: the part of answer quality that context can deliver at all.

**Headroom share**:
The fraction of the headroom a condition closes, measured from No-Context towards Oracle.

### Judge validation

**Panel** (Judge-Panel):
The three judges, from three families apart from every generator's, whose valid votes decide each verdict by majority. On confirmation queries the last judge is asked only where the first two disagree or one of their votes is invalid, since otherwise it cannot change the verdict; on exploration queries all three vote. The first judge breaks a tie between two valid votes. Trusted through judge validation.
_Avoid_: jury, ensemble

**Verdict**:
The panel's correct-or-incorrect call on one trial's generated answer, against the reference answer. A trial whose judges give too few valid votes has none and drops out of the analysis.
_Avoid_: judge answer, judge score, grade

**Human label**:
A human annotator's correct-or-incorrect call on one trial's generated answer, made blind to the condition and the verdict.
_Avoid_: ground truth, gold label, annotation

**Human majority**:
The human label most raters gave on one trial of the label sample. It is the reference for judge validation.
_Avoid_: consensus label, gold label

**Judge validation**:
Comparing verdicts with human labels on a stratified sample of trials. If agreement, measured as Krippendorff's α, clears a threshold fixed in advance (0.667), the verdicts stand in for human labels on every trial, and the measured disagreement is the error margin.
_Avoid_: judge agreement, judge evaluation
