# How are faithfulness, answer correctness and LLM judges defined and validated?

Ticket: [How are faithfulness, answer correctness and LLM judges defined and validated?](https://github.com/LorexGitHub/retrieval-arena/issues/8), part of the map [Map: retrieval-arena v2 thesis harness](https://github.com/LorexGitHub/retrieval-arena/issues/1). Researched 2026-09-26 against library source at RAGAS v0.4.3, openevals-js 0.2.2, autoevals js-0.3.0 and @langchain/classic 1.0.49.

## Question

How is faithfulness defined in RAG evaluation, and how is answer correctness defined (RAGAS and alternatives)? How do the TypeScript implementations compute them (openevals, autoevals, LangChain.js), and what does each need per trial: reference answer, context, number of judge calls? How does published work validate an LLM judge against human annotations: sample sizes, rating scales, agreement statistics, acceptance thresholds and known biases?

## Answer

- **Faithfulness** means the share of the answer's claims that can be inferred from the context the generator was given. **Answer correctness** means agreement with the reference answer. RAGAS computes answer correctness as 0.75 × claim-level F1 plus 0.25 × embedding cosine. Both are judge computations with 2 to 4 judge calls each. Neither is validated for pointwise scoring by RAGAS itself.
- **TypeScript.** openevals makes one rubric call per metric. autoevals ports RAGAS: faithfulness takes 2 calls, answer correctness 1 call plus embeddings, and Factuality is a single 5-way classifier call. RAGAS itself is Python only. Per trial, a metric bundle costs between 2 and 7 judge calls, so 6.5k trials need roughly 13k to 45k judge calls.
- **Faithfulness is degenerate for No-Context**, which has no context to be faithful to. RAGAS returns NaN for an answer with no claims, autoevals returns 0, and RAGAS answer correctness scores such an answer's factuality as a perfect 1.0. The primary answer-quality outcome must be reference-based, and abstention handling must be defined explicitly.
- **Validation practice.** Annotate a stratified sample. Report Cohen's κ for binary labels, weighted κ or Krippendorff's α for ordinal labels, and Spearman ρ for graded scores. Never report percent agreement alone. Compare against Landis & Koch bands, Krippendorff's .667/.800, or human–human agreement. ARES asks for at least 50 annotations, "several hundred" ideally. With 50 to 100 items, κ ≈ 0.7 carries a 95% CI of about ±0.14 to ±0.20.
- **7–14B judges.** On binary reference-guided short-answer QA, these judges reach Scott's π of about 0.67 to 0.78, against 0.96 human–human. A lexical "contains" check reaches about 0.64 and ranks systems almost exactly like GPT-4 Turbo. Cheap deterministic metrics are worth computing for every trial.

## Findings

### 1. Metric definitions

- **Faithfulness, as RAGAS originally defined it.** The answer is faithful "if the claims that are made in the answer can be inferred from the context". An LLM extracts statements S, verifies each one against the context, and scores F = |V|/|S| ([Es et al., EACL 2024 demo](https://aclanthology.org/2024.eacl-demo.16/); [arXiv](https://arxiv.org/abs/2309.15217)). The paper defines answer *relevance*, not answer correctness ([arXiv HTML](https://arxiv.org/html/2309.15217)).
- **Faithfulness in current RAGAS (0.4.3, `ragas.metrics.collections.Faithfulness`).** The inputs are `user_input`, `response` and `retrieved_contexts`. The metric makes 2 LLM calls: statement generation, then one batched NLI-verdict call over all statements against the joined contexts. It returns **NaN when no statements are extracted** ([source](https://github.com/explodinggradients/ragas/blob/v0.4.3/src/ragas/metrics/collections/faithfulness/metric.py); [docs](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)). A `FaithfulnesswithHHEM` variant uses Vectara's open HHEM-2.1 classifier for hallucination detection. The docs mark the legacy `ragas.metrics` API for removal in 1.0 ([docs](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)).
- **Answer correctness in RAGAS (`AnswerCorrectness`).** The formula is `np.average([factuality, similarity], weights=[0.75, 0.25])`, with β = 1:
  - *Factuality* is an F-score over TP/FP/FN statements. The docs give F1 = |TP| / (|TP| + 0.5·(|FP| + |FN|)).
  - *Similarity* is the embedding cosine of response and reference.
  - It makes 3 LLM calls (statements from the response, statements from the reference, then TP/FP/FN classification) plus 2 embeddings. With `weights=[1.0, 0.0]` it needs no embeddings.
  - If either statement list is empty, the code sets **factuality = 1.0** ("assume perfect match").

  Sources: [source](https://github.com/explodinggradients/ragas/blob/v0.4.3/src/ragas/metrics/collections/answer_correctness/metric.py), [docs](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_correctness/).
- **Newer RAGAS alternatives:**
  - **`FactualCorrectness`** decomposes claims and checks them by NLI in both directions: response→reference for precision, reference→response for recall. In the default `f1` mode that takes 4 LLM calls; `precision` mode takes 2. Atomicity and coverage are tunable, and the score is rounded to 2 decimals ([source](https://github.com/explodinggradients/ragas/blob/v0.4.3/src/ragas/metrics/collections/factual_correctness/metric.py)).
  - **`AnswerAccuracy`** is NVIDIA's "dual-judge" metric. It makes 2 calls with response and reference swapped, rates on a {0, 2, 4} scale normalised to 0–1, retries invalid ratings up to 5 times, and returns NaN if both judges fail ([source](https://github.com/explodinggradients/ragas/blob/v0.4.3/src/ragas/metrics/collections/answer_accuracy/metric.py)).
  - **`ResponseGroundedness`** is the same design against the context, on a {0, 1, 2} scale ([source](https://github.com/explodinggradients/ragas/blob/v0.4.3/src/ragas/metrics/collections/response_groundedness/metric.py)).
- **Single-call rubric definitions:**
  - openevals `CORRECTNESS_PROMPT` asks for "accurate and complete information", no factual errors and all parts of the question addressed, optionally using the reference ([prompt](https://github.com/langchain-ai/openevals/blob/main/js/src/prompts/quality/correctness.ts)).
  - openevals `RAG_GROUNDEDNESS_PROMPT` asks whether claims are "directly supported by the retrieved context" ([prompt](https://github.com/langchain-ai/openevals/blob/main/js/src/prompts/rag/groundedness.ts)).
  - autoevals `Factuality` is a 5-way classifier: subset 0.4, superset 0.6, same 1, disagreement 0, immaterial difference 1 ([template](https://github.com/braintrustdata/autoevals/blob/main/templates/factuality.yaml)).
  - The LangChain QA grader gives a binary CORRECT/INCORRECT verdict ([prompt](https://github.com/langchain-ai/langchainjs/blob/main/libs/langchain-classic/src/evaluation/qa/prompt.ts)).

### 2. Implementations and what each needs per trial

| Implementation (language) | Metric | Inputs | Judge calls | Other needs / empty-answer behaviour |
|---|---|---|---|---|
| RAGAS 0.4.3 (Python) | Faithfulness | query, answer, contexts | 2 | no statements → NaN |
| RAGAS | AnswerCorrectness | query, answer, reference answer | 3 | 2 embeddings; no statements → factuality 1.0 |
| RAGAS | FactualCorrectness (f1) | answer, reference answer | 4 (2 in precision mode) | – |
| RAGAS | AnswerAccuracy / ResponseGroundedness | + reference answer / contexts | 2 each | up to 5 retries per call |
| autoevals js-0.3.0 (TS) | Faithfulness | query, answer, context | 2 | no statements → **0** ([source](https://github.com/braintrustdata/autoevals/blob/main/js/ragas.ts)) |
| autoevals | AnswerCorrectness | query, answer, `expected` | 1 (TP/FP/FN in one prompt) | 2 embeddings; weights 0.75/0.25 ([source](https://github.com/braintrustdata/autoevals/blob/main/js/ragas.ts)) |
| autoevals | Factuality | query, answer, `expected` | 1 | – |
| openevals-js 0.2.2 (TS) | correctness / groundedness | inputs, outputs, reference_outputs (optional) / context, outputs | 1 each | boolean score by default; `continuous` or `choices` for scales ([README](https://github.com/langchain-ai/openevals)) |
| @langchain/classic 1.0.49 (TS) | QA / criteria / embedding distance | query, answer, reference answer | 1 | legacy `langchain/evaluation` moved here in LangChain.js v1 ([tree](https://github.com/langchain-ai/langchainjs/tree/main/libs/langchain-classic/src/evaluation)) |
| deterministic | EM, token F1, containment, token recall | answer, reference answer | 0 | – |

**Serving requirements:**
- openevals calls `judge.withStructuredOutput(jsonSchema)`. The schema holds `reasoning` then `score` by default (`useReasoning` defaults to true, and the reasoning must end "Thus, the score should be: …"). Any LangChain chat instance that supports structured output can be the judge ([llm.ts](https://github.com/langchain-ai/openevals/blob/main/js/src/llm.ts); [README](https://github.com/langchain-ai/openevals)).
- autoevals uses the OpenAI chat-completions client with **forced `tool_choice` function calls**. `openAiBaseUrl` / `OPENAI_BASE_URL` can point it at any compatible server ([oai.ts](https://github.com/braintrustdata/autoevals/blob/main/js/oai.ts); [ragas.ts](https://github.com/braintrustdata/autoevals/blob/main/js/ragas.ts)).
- RAGAS collections expect "instructor LLMs with structured output" ([source](https://github.com/explodinggradients/ragas/blob/v0.4.3/src/ragas/metrics/collections/answer_correctness/metric.py)).

**Cost at 6.5k trials:**

| Metric bundle | Judge calls per trial | Total judge calls |
|---|---|---|
| openevals correctness + groundedness | 2 | 13k |
| autoevals Faithfulness + AnswerCorrectness + Factuality | 4 | 26k |
| RAGAS Faithfulness + AnswerCorrectness + one holistic judge score | 6 | 39k |
| Same, with FactualCorrectness (f1) instead of AnswerCorrectness | 7 | 45.5k |

Retries and reasoning tokens come on top. My arithmetic.

**Cheaper faithfulness.** MiniCheck is a 770M-parameter fact-checker with "GPT-4-level performance but for 400x lower cost" on LLM-AggreFact. It is Python, not TypeScript ([Tang et al., EMNLP 2024](https://arxiv.org/abs/2404.10774)).

### 3. Deterministic answer metrics and how they track judges

- **SQuAD EM/F1.** Both normalise text (lowercase; strip punctuation, the articles a/an/the, and extra whitespace) and take the maximum over reference answers. F1 is token overlap ([official v1.1 script copy](https://github.com/huggingface/evaluate/blob/main/metrics/squad/compute_score.py); [Rajpurkar et al. 2016](https://aclanthology.org/D16-1264/)).
- **Verbose answers break EM/F1.** Instruction-following generators' "verbosity makes … EM and F1 unreliable". [Adlakha et al. (TACL 2024)](https://arxiv.org/abs/2307.16877) compared metrics with human judgments on 1,200 annotated responses; human κ was 0.764 ([HTML](https://arxiv.org/html/2307.16877v2)). Spearman ρ with human judgments:

  | Metric | Spearman ρ |
  |---|---|
  | EM | 27.3 |
  | F1 | 47.3 |
  | Token **recall** (share of reference-answer tokens in the response) | 60.0 |
  | BEM | 53.7 |
  | GPT-3.5 judge | 61.4 |
  | GPT-4 judge | 67.5 |

  For faithfulness (544 responses, human κ 0.706), **K-Precision** (share of response tokens found in the context) reached 49.8, against 55.0 for a GPT-4 critic and 23.9 for a GPT-3.5 critic.
- **"contains" vs judges.** On binary TriviaQA judging, a lexical "contains" check reached Scott's π ≈ 0.64 and exact match ≈ 0.47. Yet "contains" ranked the exam-taker LLMs with rank correlation 0.99, "similarly to GPT-4 Turbo" ([Thakur et al.](https://arxiv.org/html/2406.12624)).
- **Lexical matching undercounts correct answers.** On NQ-open, it underestimates: InstructGPT's accuracy rises "by nearly +60%" under manual evaluation. Automated judges "struggle in detecting hallucinations" and fail on long-form answers ([Kamalloo et al., ACL 2023](https://aclanthology.org/2023.acl-long.307/)).

### 4. Judge-validation practice

**Sample sizes and designs:**

| Study | What was annotated | n | Statistic |
|---|---|---|---|
| RAGAS / WikiEval | **Pairwise** preference between an answer with context and one generated without context; 2 annotators (≈95% agreement on faithfulness) | Questions from 50 Wikipedia pages | Share of pairs where the metric picks the human-preferred answer. Faithfulness 0.95, answer relevance 0.78, context relevance 0.70; judge gpt-3.5-turbo-16k ([HTML](https://arxiv.org/html/2309.15217)) |
| ARES (NAACL 2024) | Query–passage–answer triples; judges are fine-tuned on synthetic data | "at least 50 examples but several hundred examples is ideal"; README example uses 300 | Prediction-powered inference confidence intervals ([paper](https://arxiv.org/abs/2311.09476); [README](https://github.com/stanford-futuredata/ARES)) |
| Adlakha et al. | Correctness and faithfulness | 1,200 and 544 responses | Spearman / Kendall; human κ reported ([HTML](https://arxiv.org/html/2307.16877v2)) |
| Thakur et al. ("Judging the Judges", v6 2025) | 400 TriviaQA questions, 9 exam-taker LLMs, 13 judges, 3 annotators, binary correct/incorrect with reference answer | 400 questions | Scott's π plus percent agreement; human π 0.962 ([HTML](https://arxiv.org/html/2406.12624)) |
| JUDGE-BENCH (ACL 2025) | 20 datasets, 11 LLMs | varies | Cohen's κ (categorical), Spearman ρ (graded) ([abs](https://arxiv.org/abs/2406.18403); [HTML](https://arxiv.org/html/2406.18403)) |
| Zheng et al. (NeurIPS 2023 D&B) | MT-bench expert pairwise votes | – | GPT-4–expert agreement 66% with ties / 85% without, vs human–human 63% / 81% ([abs](https://arxiv.org/abs/2306.05685); [HTML](https://arxiv.org/html/2306.05685v4)) |

**Scales in use:** binary (Thakur; openevals default; LangChain QA), 3-level (RAGAS AnswerAccuracy 0/2/4, ResponseGroundedness 0/1/2), 5 categories (autoevals Factuality), 1–10 single-answer grading (Zheng), and continuous claim ratios (RAGAS).

**Statistics and thresholds:**
- Cohen's κ for two raters on nominal labels ([Cohen 1960](https://doi.org/10.1177/001316446002000104)).
- Weighted κ for ordinal labels ([Cohen 1968](https://doi.org/10.1037/h0026256)).
- Krippendorff's α for any number of raters, any level of measurement, missing data, and "large and small sample sizes alike, not requiring a minimum" ([Krippendorff 2011](https://www.asc.upenn.edu/sites/default/files/2021-03/Computing%20Krippendorff%27s%20Alpha-Reliability.pdf)).
- Customary thresholds:
  - Landis & Koch bands: 0.41–0.60 moderate, 0.61–0.80 substantial, above 0.80 almost perfect ([1977](https://doi.org/10.2307/2529310)).
  - Krippendorff: rely on α ≥ .800, and use .667 ≤ α < .800 only for tentative conclusions ([2004](https://doi.org/10.1111/j.1468-2958.2004.tb00738.x)).
  - Landis & Koch is *unverified from the primary text here*; see Open questions. Krippendorff was checked on 2026-10-31 in the author's manuscript ([Penn repository](https://repository.upenn.edu/handle/20.500.14332/1886)), "Recommendations" (iii) and endnote 14. The thresholds are stated for α only, and (ii) rejects Cohen's κ for reliability. The project switched judge validation to α on that basis (analysis-plan.md, decision of 2026-10-31).
- Judge papers mostly benchmark against human–human agreement rather than a fixed cut-off (Zheng; Thakur).
- Thakur et al. show "high percent agreement can still give scores that differ 10-20 points from human-assigned scores". Report a chance-corrected statistic, not percent agreement alone.

**Precision of the exposé's 50–100 annotations** (my calculation with Cohen's large-sample SE √(p_o(1−p_o)/(n(1−p_e)²)); bootstrap in practice):
- Binary labels with balanced marginals and κ = 0.70: 95% CI ±0.20 at n = 50, ±0.14 at n = 100, ±0.10 at n = 200.
- With 80% of answers correct, the CI at n = 100 widens to about ±0.18.
- Spearman ρ = 0.70 (Fisher z): [0.52, 0.82] at n = 50, [0.58, 0.79] at n = 100.

**Judges of our size.** Scott's π on binary reference-guided TriviaQA ([Thakur et al.](https://arxiv.org/html/2406.12624); values read from the v6 HTML, check against the table before quoting):

| Judge | Scott's π |
|---|---|
| Llama-3 / 3.1 70B | 0.88 |
| Llama-3.1 8B | 0.78 |
| Llama-2 13B | 0.75 |
| Mistral 7B | 0.67 |
| JudgeLM-7B | 0.66 |
| Llama-2 7B | 0.47 |
| humans | 0.96 |

JUDGE-BENCH found open 70B-class LLMs close to GPT-4o on some tasks. It also found that all LLMs align worse when judging machine-generated text than human text, and align better with non-expert annotators than with experts ([HTML](https://arxiv.org/html/2406.18403)).

**Known biases:**
- *Position* (pairwise). GPT-4 was consistent under an answer swap in 65.0% of cases, GPT-3.5 46.2%, Claude-v1 23.8% ([Zheng et al.](https://arxiv.org/html/2306.05685v4)).
- *Verbosity*. A "repetitive list" attack fooled GPT-3.5 and Claude-v1 in 91.3% of cases and GPT-4 in 8.7% ([Zheng et al.](https://arxiv.org/html/2306.05685v4)).
- *Self-enhancement*. GPT-4 favoured its own answers with a 10% higher win rate and Claude-v1 with 25% ([Zheng et al.](https://arxiv.org/html/2306.05685v4)). Self-preference grows linearly with an LLM's ability to recognise its own text ([Panickssery et al.](https://arxiv.org/abs/2404.13076)).
- *Leniency*, *reference-order sensitivity* (an answer is judged correct more often if the reference appears early), *dummy answers* judged correct, and small judges losing alignment as instructions get longer ([Thakur et al.](https://arxiv.org/html/2406.12624)).
- *Self-inconsistency*. LLM judges show "low intra-rater reliability … across different runs", "almost arbitrary in the worst case" ([Haldar & Hockenmaier, EMNLP 2025](https://arxiv.org/abs/2510.27106)). This is the SmolLM-135M lesson.
- *Mitigations*: swap positions, few-shot examples, chain-of-thought, and reference-guided grading. Reference-guided grading cut GPT-4's math grading failures from 14/20 to 3/20 ([Zheng et al.](https://arxiv.org/html/2306.05685v4)).

## Implications for the map

- **"How is answer quality scored?"**
  - The headroom outcome must be defined for No-Context, so it has to be **reference-based correctness**, not faithfulness. Keep faithfulness as a secondary generation metric for trials that have context, and record it as undefined for No-Context rather than 0. This is an *amendment* to the exposé's "every metric for every trial".
  - Choose between three options:
    - (a) one validated reference-guided judge on a binary or 3-level scale, in TypeScript (openevals style, 1 call);
    - (b) claim-level RAGAS answer correctness (3 calls plus an embedding in the outcome), in Python;
    - (c) the deterministic metrics.
  - Compute token recall and containment for every trial at zero judge cost.
  - If (b) is chosen, its 0.25 similarity term brings an embedding model into the outcome. Use one outside the roster, or set weights to [1, 0].
  - Define abstentions explicitly (see Surprises).
- **"How is the judge validated?"**
  - Validate *every* judged metric that serves as an outcome.
  - Use n ≥ 100 if possible, since 50 gives κ ± 0.2. Stratify the sample across conditions, including Oracle and No-Context, so labels are not skewed.
  - Report κ (binary), weighted κ or α (ordinal) and Spearman (graded), with bootstrap CIs, alongside percent agreement.
  - Pre-register a threshold: α or κ ≥ .667 as a floor, .80 as the target.
  - Add a test–retest run of the judge and bias probes: longer answer, swapped reference order, dummy answer.
  - Judge noise attenuates any correlation with retrieval metrics by about √reliability (Spearman's correction, [1904](https://doi.org/10.2307/1412159)). Feed the reliability into "What is the analysis plan?".
- **"Which generator and judge, served how?"**
  - The judge should come from a different family than the generator (self-preference).
  - The serving stack must support JSON-schema structured output (openevals, RAGAS) or forced tool calls (autoevals).
  - Judge calls per trial (2–7), times output length with reasoning on or off, sets the wall-clock. This belongs to the "Run budget" fog.
  - 8–14B judges reach π ≈ 0.67–0.78 on the easiest (binary short-answer) format. Keep judge prompts short.
- **"What k, metric cutoffs, prompt and answer format does every trial use?"**
  - Short answers make EM, containment and recall meaningful and judging cheaper.
  - Whether the generator may abstain changes No-Context scores under every metric.

## Open questions and surprises

- **Surprise: RAGAS's own validation is weak evidence for us.** It is pairwise, on an easy contrast (answer with context vs without, essentially Oracle vs No-Context), over questions from 50 pages. It says nothing about pointwise reliability among retriever conditions.
- **Surprise: abstentions score inconsistently.** In RAGAS answer correctness, an answer with no extractable statements, such as "I don't know", gets factuality 1.0, so ≥ 0.75 overall. RAGAS faithfulness returns NaN and autoevals faithfulness returns 0. Whether the statement extractor returns an empty list for an abstention depends on the judge; this is untested.
- **Surprise: lexical containment keeps pace with a GPT-4-class judge at ranking systems** on short answers (rank correlation 0.99). The thesis ranks conditions, so containment or recall may be a strong co-primary outcome.
- **Open: small judges and RAGAS's schemas.** Can 7–14B judges reliably fill RAGAS's long multi-statement JSON schemas? This is untested; worth a pilot probe with parse-failure and retry rates.
- **Open: a second annotator.** Is there one, to measure the human–human ceiling on a subset? Without one, only judge–human agreement is reportable.
- **Open: TypeScript vs Python.** The harness can reuse the TS ports (older RAGAS prompts), or call RAGAS 0.4.3 from Python.
- **Unverified here.** These are cited by DOI but were not re-read from the primary text in this session:
  - Landis & Koch's bands. (Krippendorff's .667/.800 wording was checked on 2026-10-31; see §4.)
  - Spearman's attenuation formula.
- **Unverified here.** Thakur et al.'s per-judge π values and Zheng et al.'s bias figures were read from arXiv HTML through a summariser. Check them against the tables before quoting in the thesis.
