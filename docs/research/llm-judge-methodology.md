# Is "validate the judge on a human sample, then judge everything" a valid research method?

Researched 2026-10-10 against the papers' arXiv, ACL Anthology, NeurIPS, ICLR and ICML pages. The numbers for this project come from [judge-validation.md](judge-validation.md) and [trial-run/judge-correction.md](trial-run/judge-correction.md).

## Question

The thesis grades thousands of answers with an LLM judge. A human labels a sample of 150, the two are compared, and the judge then grades everything. Is that a recognised method? What are its pros and cons? And how should the paper report a judge that is sometimes wrong?

## Answer

- **Yes, it is the standard pattern, with conditions.** Validating an automatic measure against human judgments on a sample, then applying it at scale, goes back to BLEU, which was justified by its correlation with human rankings of translation systems ([Papineni et al., ACL 2002][bleu]). For LLM judges the same logic appears in [Zheng et al. (NeurIPS 2023)][zheng] and [Chiang & Lee (ACL 2023)][chiang]. RAG evaluation uses it too: [ARES (NAACL 2024)][ares] asks for "approximately 150 annotated datapoints or more", which is the size of our sample.
- **The argument is not "94% agreement, so they are identical".** A valid argument has four parts:
  1. Chance-corrected agreement (Cohen's κ) on a blind, untouched sample, against a threshold fixed in advance.
  2. A check that the errors do not favour some conditions over others.
  3. Uncertainty that includes the judge's errors.
  4. A limitation statement.

  Percent agreement alone can hide large score differences ([Thakur et al.][thakur]).
- **94% is not "the chance our result is wrong".** It is a per-answer error rate. Errors that hit every model equally cancel out when comparing models. What can change a conclusion is an error that differs between models, for example a judge that is more lenient on weaker retrievers. The paper therefore reports judge-based results *plus* evidence that the conclusions survive the judge's errors.
- **The statistically clean version combines the two kinds of labels.** Prediction-powered inference (PPI) uses the human sample to estimate the judge's bias and corrects every estimate for it. The confidence intervals then hold with respect to human judgment ([Angelopoulos et al., 2023][ppi]). ARES, [AutoEval Done Right (ICML 2025)][autoeval] and [Prediction-Powered Ranking (NeurIPS 2024)][ppr] apply exactly this to LLM evaluation.

## Is it standard? What the literature says

| paper | what it shows | relevance here |
|---|---|---|
| [Papineni et al., ACL 2002][bleu] (BLEU) | An automatic metric is justified by correlating it with human judgments of system rankings | the original "validate on humans, then automate" argument |
| [Zheng et al., NeurIPS 2023][zheng] (MT-Bench) | GPT-4 as judge reaches "over 80% agreement" with human preferences, "the same level of agreement between humans"; also documents position, verbosity and self-enhancement biases | the standard citation for LLM-as-a-judge |
| [Chiang & Lee, ACL 2023][chiang] | LLM ratings consistent with expert human ratings on story generation and adversarial attacks | early evidence that LLMs can replace human evaluation on some tasks |
| [Saad-Falcon et al., NAACL 2024][ares] (ARES) | RAG evaluation with LLM judges plus "a human preference validation set of approximately 150 annotated datapoints or more", corrected with PPI. Below about 100 to 150 annotations ARES "cannot meaningfully distinguish" RAG systems | closest match to our setup, and our sample size |
| [Thakur et al.][thakur] (Judging the Judges) | Judges with over 90% agreement can still be 10 to 20 points off the human scores, so report Scott's π or κ. Humans agree at π = 0.96. Judges lean lenient. Cheap judges still rank systems well (Spearman 0.98 to 0.99) | why we report κ, the leniency we found, and that rankings are more robust than absolute scores |
| [Bavaresco et al., ACL 2025][judgebench] (JUDGE-BENCH) | Over 20 tasks and 11 LLMs, judge reliability varies a lot by task and property; LLMs "should be carefully validated against human judgments before being used as evaluators" | validation must be per task, which is what we do |
| [Angelopoulos et al., 2023][ppi] (PPI) | Combines many predictions with few gold labels into confidence intervals that stay valid, and are tighter the better the predictions are | the method for "the judge can be wrong" |
| [Boyeau et al., ICML 2025][autoeval] (AutoEval Done Right) | PPI for model evaluation with AI labels; human data corrects the bias in the AI labels, raising the effective human sample size by up to 50% with GPT-4 | PPI applied to model evaluation |
| [Chatzi et al., NeurIPS 2024][ppr] (Prediction-Powered Ranking) | Rankings built only from LLM judgments "are often inconsistent with human pairwise preferences"; gives rank-sets that cover the human ranking with a chosen probability | the risk for "model X is best" claims |
| [Dorner et al., ICLR 2025][dorner] | When the judge is no more accurate than the evaluated model, no debiasing can cut the needed ground-truth labels by more than half | the limit of the approach |
| [Panickssery et al., NeurIPS 2024][selfpref] | LLM evaluators recognise and favour their own generations | why our judge comes from another model family |
| [Shankar et al., UIST 2024][shankar] | "Criteria drift": grading outputs changes the grader's own criteria | why the labelling rule must be written down (see [judge-validation.md](judge-validation.md)) |
| [Rogan & Gladen, Am. J. Epidemiol. 1978][rogan] | Corrects a measured rate for a test's known sensitivity and specificity | a simple correction for the judge's leniency |

**Verdict.** The method is valid and common. It is not valid if:

- the paper reports only percent agreement;
- the validation sample was used to tune the judge;
- the sample does not cover what the judge later grades;
- the judge is treated as error-free when reporting uncertainty.

## Pros and cons for this thesis

**Pros:**

- **Scale.** The main run has about 9,100 trials. The judge grades them in about 2 hours; a human could not.
- **Consistency and reproducibility.** It applies the same rule to every answer, at temperature 0 with a fixed seed. It is an open-weights model whose digest is recorded in `manifest.json`. Human graders drift over thousands of items ([Shankar et al.][shankar]).
- **Measured, not assumed.** κ = 0.873 [0.772, 0.949] on 120 untouched trials, above the threshold fixed in advance (`spec-v2.md` §7).
- **Better than the alternatives.** On the same labels, exact match reaches κ 0.18, containment 0.23, and the best tuned token metric 0.53 ([judge-validation.md](judge-validation.md)).
- **Human effort goes where it counts.** 150 labels, not thousands.

**Cons:**

- **Human labels are not ground truth either.** There is one annotator, and on my reading about 6 of the 11 disagreements are questionable labels. The best fix is a second annotator on about 50 items.
- **The judge leans lenient.** 9 of 11 disagreements are judge-accepts and human-rejects, so absolute accuracy is inflated, most for partial answers.
- **The errors may not be the same for every model.** Leniency shows on partial answers, and weaker retrievers produce more of them, so the judge could shrink the gaps between models. Per condition the judge's offset ranges from −0.05 to +0.14, from about 21 labels each, so this is noisy.
- **Narrow coverage.** The sample is RepLiQA only, and 5 of the 10 roster models. The main run's annotation sample covers all 13 conditions, but with only about 9 trials each.
- **Judge-only confidence intervals are too narrow.** They treat the judge as truth. The next section shows what they look like with the judge's error included.

## What correcting for the judge does to the trial's numbers

From [trial-run/judge-correction.md](trial-run/judge-correction.md), correctness per condition with 95% CIs:

| condition | judge only (150 trials) | human only (about 21 labels) | PPI: judge corrected by the human labels |
|---|---|---|---|
| oracle | 0.960 [0.929, 0.991] | 1.000 | 0.953 [0.917, 0.990] |
| bm25 | 0.913 [0.868, 0.958] | 0.857 [0.707, 1.000] | 0.812 [0.674, 0.950] |
| bge-base | 0.800 [0.736, 0.864] | 0.826 [0.671, 0.981] | 0.795 [0.653, 0.937] |
| bge-small | 0.800 [0.736, 0.864] | 0.682 [0.487, 0.876] | 0.714 [0.573, 0.855] |
| minilm-l6 | 0.720 [0.648, 0.792] | 0.524 [0.310, 0.737] | 0.586 [0.414, 0.757] |
| minilm-l12 | 0.513 [0.433, 0.593] | 0.286 [0.092, 0.479] | 0.495 [0.368, 0.622] |
| no_context | 0.227 [0.160, 0.294] | 0.095 [0.000, 0.221] | 0.303 [0.183, 0.424] |

- **The order mostly survives.** The PPI estimates keep the judge's order, except that bge-base moves ahead of bge-small, where the judge had a tie.
- **BM25's lead shrinks.** Against bge-base it goes from 0.113 with the judge alone to 0.017 after correction. A claim like "BM25 is the best retriever" is therefore weaker than the judge-only numbers suggest. This is the case [Chatzi et al.][ppr] warn about.
- **The corrected intervals are wider than judge-only.** They now include the judge's error. They are still much narrower than the human labels alone.
- **This is too little data for final per-model claims.** With about 21 labels per condition the correction is noisy. In the main run's sample (120 val trials over 13 conditions, about 9 each) it would be noisier still. Per-model PPI needs about 20 or more labels per condition, which means about 260 labels in total.

## How to put it in the paper

**Methods, judge.** Name the model and its family (it differs from the generator's), the binary verdict against the reference answer, temperature 0, the JSON schema, and that the judge is blind to the condition. Cite [Zheng et al.][zheng] and [Thakur et al.][thakur].

**Methods, validation.** Example wording. It predates the switch to Krippendorff's α on 2026-10-31 ([analysis-plan.md](../analysis-plan.md), last section). Read "Krippendorff's α" for "Cohen's κ", and use the pilot α of 0.873 (95% CI 0.773 to 0.949).

> "A human annotator labelled a stratified, blinded sample of 150 trials (30 development, 120 validation) without seeing the condition or the judge's verdict. The acceptance criterion, fixed before labelling, was Cohen's κ ≥ 0.667 on the validation set. The judge reached κ = 0.873 (95% CI 0.772 to 0.949; 94.2% agreement; sensitivity 0.97, specificity 0.89), above the threshold and comparable to judges reported by Thakur et al."

**Results.** Report judge-based results as primary. Then add a robustness paragraph:

> "On the labelled sample, human and judge order all conditions identically (Spearman 1.0). Most disagreements are lenient judge verdicts (9 of 11). Correcting each condition's accuracy with prediction-powered inference (Angelopoulos et al., 2023) changes the estimates by up to 0.13 and leaves the order unchanged except for one tie."

**Discussion and limitations.**

- one annotator, so no human ceiling;
- the judge's leniency on partial answers;
- validation on one dataset;
- dependence on the judge model.

**Avoid writing** "the result is wrong with probability 6%". Per-answer disagreement is not the probability that a comparison between models is wrong. Instead, report the corrected intervals, or show that the conclusion holds under the human labels.

## Sources

[bleu]: https://aclanthology.org/P02-1040/
[zheng]: https://arxiv.org/abs/2306.05685
[chiang]: https://aclanthology.org/2023.acl-long.870/
[ares]: https://aclanthology.org/2024.naacl-long.20
[thakur]: https://arxiv.org/abs/2406.12624
[judgebench]: https://arxiv.org/abs/2406.18403
[ppi]: https://arxiv.org/abs/2301.09633
[autoeval]: https://proceedings.mlr.press/v267/boyeau25a.html
[ppr]: https://papers.neurips.cc/paper_files/paper/2024/hash/cd47cd67caa87f5b1944e00f6781598f-Abstract-Conference.html
[dorner]: https://arxiv.org/abs/2410.13341
[selfpref]: https://papers.nips.cc/paper_files/paper/2024/hash/7f1f0218e45f5414c79c0679633e47bc-Abstract-Conference.html
[shankar]: https://arxiv.org/abs/2404.12272
[rogan]: https://doi.org/10.1093/oxfordjournals.aje.a112510

- Papineni, Roukos, Ward, Zhu. BLEU: a method for automatic evaluation of machine translation. ACL 2002.
- Zheng et al. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and Benchmarks.
- Chiang, Lee. Can Large Language Models Be an Alternative to Human Evaluations? ACL 2023.
- Saad-Falcon, Khattab, Potts, Zaharia. ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems. NAACL 2024.
- Thakur, Choudhary, Ramayapally, Vaidyanathan, Hupkes. Judging the Judges: Evaluating Alignment and Vulnerabilities in LLMs-as-Judges. arXiv 2406.12624 (v6).
- Bavaresco et al. LLMs instead of Human Judges? A Large Scale Empirical Study across 20 NLP Evaluation Tasks. ACL 2025.
- Angelopoulos, Bates, Fannjiang, Jordan, Zrnic. Prediction-Powered Inference. arXiv 2301.09633; Science 2023.
- Boyeau, Angelopoulos, Yosef, Malik, Jordan. AutoEval Done Right: Using Synthetic Data for Model Evaluation. ICML 2025.
- Chatzi, Straitouri, Thejaswi, Gomez Rodriguez. Prediction-Powered Ranking of Large Language Models. NeurIPS 2024.
- Dorner, Nastl, Hardt. Limits to scalable evaluation at the frontier: LLM as Judge won't beat twice the data. ICLR 2025.
- Panickssery, Bowman, Feng. LLM Evaluators Recognize and Favor Their Own Generations. NeurIPS 2024.
- Shankar, Zamfirescu-Pereira, Hartmann, Parameswaran, Arawjo. Who Validates the Validators? UIST 2024.
- Rogan, Gladen. Estimating prevalence from the results of a screening test. American Journal of Epidemiology 107(1), 71-76, 1978.
