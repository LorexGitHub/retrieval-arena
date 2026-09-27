# Which statistics fit trials nested in queries?

Research ticket: [LorexGitHub/retrieval-arena#9](https://github.com/LorexGitHub/retrieval-arena/issues/9) · map: "Map: retrieval-arena v2 thesis harness"

## Question

Every query runs under every condition, so trials are nested in queries (and crossed with conditions). Which methods answer the exposé's analyses validly: CIs for correlations between retrieval and generation metrics, separating within-query from between-query association, explained variance per retrieval metric, paired tests between conditions with multiple-comparison correction, CIs for headroom shares, and locating a saturation point? Which Python (or TypeScript) libraries implement them?

## Answer

**One rule covers everything: the query is the resampling unit.** Queries are the random sample. Conditions are fixed (a chosen roster, not a sample of embedding models). So every interval comes from a one-way **query-level cluster bootstrap**, in which each resampled query brings all of its trials. With ~500 queries this is far from the few-clusters regime (5–30) where cluster methods break down.

| Analysis the exposé promises | Recommended method | Tooling (Python) |
|---|---|---|
| Correlation retrieval metric ↔ answer quality, with CI | Trial-level Pearson (point-biserial for Hit Rate@k) and Kendall τ-b, **CI by query cluster bootstrap** (BCa, percentile as check). Never Fisher-z or `pearsonr` p-values on trials. | `scipy.stats.bootstrap`, `kendalltau`, `pointbiserialr` |
| Within- vs between-query association | **Repeated-measures correlation** (rmcorr) for the within-query association, plus a **within-between mixed model** (query-mean-centred metric + query mean, random query intercept) for both effects side by side | `pingouin.rm_corr`, `statsmodels` `MixedLM` |
| Explained variance per retrieval metric | One single-predictor model per metric. Report pooled R² (= r²), **within-query R² (= r_rm²)**, and Nakagawa marginal/conditional R². Also report the ICC of answer quality (how much variance is query difficulty). Compare metrics by the paired bootstrap CI of ΔR². | `statsmodels` (by hand from `cov_re`, `scale`), `linearmodels` `PanelOLS` (`rsquared_within`) |
| Pairwise tests between conditions | **Paired randomization (sign-flip) test** or paired t-test on per-query differences. Report the paired query-bootstrap CI of the mean difference as the effect size. **Holm** per metric family (BH if FDR is acceptable). No Wilcoxon. | `scipy.stats.permutation_test`, `statsmodels.stats.multitest.multipletests(method="holm")`; `ranx` for retrieval metrics only |
| CI for headroom share | Ratio of means over the same queries, with CI from a **joint query bootstrap** of all conditions (BCa). Also report the headroom's own CI; a share is only meaningful when the headroom is clearly > 0. | `scipy.stats.bootstrap(paired=True)` |
| Saturation point | Mean answer quality per distinct retrieval-metric level (rank of the first gold chunk), adjusted for the query. Isotonic fit as the descriptive curve. **Saturation level = lowest level whose answer quality is TOST-equivalent to the top level** within an a-priori smallest effect size of interest (SESOI). Segmented regression (Muggeo) only if the predictor has many distinct values, with query-bootstrap CIs for the breakpoint. | `sklearn` `IsotonicRegression`, `pingouin.tost` or bootstrap 90% CI, `piecewise-regression`, `statsmodels` `lowess` |

**Tooling.** Do the statistics in a Python notebook: pandas, SciPy, statsmodels, pingouin, linearmodels, scikit-learn, piecewise-regression, and ranx for retrieval-metric tests. The TypeScript libraries (simple-statistics, jStat) lack a bootstrap CI, a paired permutation test, multiple-comparison correction and mixed models. The TypeScript harness should only emit a long-format trial table.

**One amendment to the exposé.** Keep "pairwise bootstrap" for the *confidence intervals* of differences, but take *p-values* from a randomization test or paired t-test: the bootstrap-shift test is biased towards small p-values ([Urbano et al. 2019](https://arxiv.org/abs/1905.11096)).

## Findings

### 0. The design, and why the query is the unit

- Trials form a balanced query × condition grid: ~500 queries × 13 conditions. Correlation analyses use the 11 retriever conditions (~5,500 trials). Oracle has retrieval metrics = 1 by construction (its context *is* the gold chunk) and No-Context has none ([CONTEXT.md](https://github.com/LorexGitHub/retrieval-arena/blob/main/CONTEXT.md)). Adding anchor trials with imputed metrics would create artificial extreme points and inflate every correlation. **Anchors belong in the headroom analysis only.** (My reasoning; no source.)
- **Cluster bootstrap.** Field & Welsh show that the cluster bootstrap (resample whole clusters) gives consistent variance estimates under both the random-effect and the transformation model of clustered data. The residual bootstrap does so only under the transformation model ([Field & Welsh 2007, JRSS B 69(3):369–390](https://academic.oup.com/jrsssb/article-abstract/69/3/369/7109361)).
- **Few clusters are not our problem.** Cluster-robust inference "can over-reject … with few (five to thirty) clusters" ([Cameron, Gelbach & Miller 2008, REStat 90(3):414–427](https://ideas.repec.org/a/tpr/restat/v90y2008i3p414-427.html)). With ~500 queries this concern does not apply, so the plain pairs cluster bootstrap suffices. The wild cluster bootstrap-t is unnecessary.
- **Conditions are fixed, so all inference is conditional on the roster.** Generalising to "embedding models in general" would need condition-level variance (crossed random effects), which ~10 embedding models cannot estimate. State this as a limitation. (My reasoning.)
- **How to cluster-bootstrap in SciPy.** `scipy.stats.bootstrap(paired=True)` "resamples an array of indices and uses the same indices for all arrays". Its default method is BCa, with 9,999 resamples. BCa limits can be NaN (`DegenerateDataWarning`) when the bootstrap distribution is degenerate. SciPy has no cluster option ([docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)), so there are two ways in:
  - (a) Pass one array per condition, each indexed by query, with `paired=True`. This suits headroom shares and pairwise differences.
  - (b) Pass the array of query IDs as the only sample, with a non-vectorised statistic that gathers those queries' trials. This suits trial-level correlations. The BCa jackknife then costs one refit per query (~500).
- **Metric ties can make BCa degenerate.** Many trials sit exactly at 0 or 1, so bootstrap distributions can be lumpy. Report percentile CIs alongside BCa and fall back to percentile when BCa returns NaN.

### 1. Correlations with confidence intervals

- **Pooling trials without clustering overstates precision.** Naive CIs on ~5,500 trials treat them as independent, but ~11 trials share each query. Use the query bootstrap for the CI of any coefficient.
- **Ties.** SciPy's `kendalltau` defaults to τ-b, which corrects for ties in each variable, and exact p-values are unavailable when ties exist ([docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html)). That makes τ-b the right rank coefficient for metrics piled at 0 and 1. Its CI comes from the bootstrap too.
- **Binary predictor.** Point-biserial r "produces the same result as `pearsonr`" ([docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pointbiserialr.html)). Hit Rate@k therefore needs no special coefficient. When both variables are binary (Hit Rate@k vs binary correctness), the difference P(correct | hit) − P(correct | miss) with a bootstrap CI is easier to read than φ.
- **Surprise: with one gold chunk, MRR@k and NDCG@k carry identical rank information.** ranx defines reciprocal rank as 1/rank of the first relevant document, and NDCG with gain rel and discount log₂(i+1) ([ranx metrics](https://amenra.github.io/ranx/metrics/)). With a single gold chunk at rank r ≤ k, that gives RR = 1/r and NDCG = 1/log₂(r+1), with both 0 beyond k. Each is a strictly decreasing function of r, and Hit Rate@k = 1[r ≤ k] coarsens the same r. Consequences:
  - Kendall τ-b and Spearman against answer quality are *identical* for MRR@k and NDCG@k on single-gold queries.
  - Pearson r and R² differ only through how the metrics space the k+1 values.
  - Real differences in predictive validity between the metrics can only come from multi-gold queries.

  (My derivation from the definitions.)

### 2. Within-query vs between-query association

- **The pooled correlation mixes two effects.** Hard queries drive both retrieval metrics and answer quality down together (between-query), while the choice of condition varies retrieval quality within a query. When the two effects differ, the pooled coefficient is "an uninterpretable weighted average of the two processes" ([Bell & Jones 2015, PSRM 3(1):133–153, preprint](https://research-information.bris.ac.uk/ws/files/34439622/FixedvsRandom.pdf)). Averaging per individual can mislead, and the two levels can even point in opposite directions (Simpson's paradox) ([Bakdash & Marusich 2017](https://www.frontiersin.org/articles/10.3389/fpsyg.2017.00456/full)).
- **Repeated-measures correlation (rmcorr)** estimates the "common intra-individual association". It is an ANCOVA with the individual (here: the query) as a factor:
  - r_rm = √(SS_metric / (SS_metric + SS_error)), with df = N(k−1) − 1. That is 500·10 − 1 = 4,999 for 500 queries × 11 retriever conditions.
  - It assumes one common slope, linearity, and i.i.d. normal errors. Its parametric CI rests on those assumptions ([Bakdash & Marusich 2017](https://www.frontiersin.org/articles/10.3389/fpsyg.2017.00456/full)).
  - Python: `pingouin.rm_corr(data, x, y, subject)` returns r, dof, pval, a parametric CI95 and power. Its model is "parallel regression lines (the same slope) with varying intercepts" ([docs](https://pingouin-stats.org/generated/pingouin.rm_corr.html)).
  - Wrap it in the query bootstrap for a CI that does not rely on normal errors (my recommendation).
- **Within-between (Mundlak) mixed model.** Fit y_qc = β₀ + β_W (x_qc − x̄_q) + β_B x̄_q + u_q + ε_qc. Here β_W is the within effect and β_B the between effect, and group-mean centring removes the collinearity between them ([Bell & Jones 2015, eq. 12](https://research-information.bris.ac.uk/ws/files/34439622/FixedvsRandom.pdf)). The authors argue a random-effects model in this form "can provide everything FE promises and more" (abstract).
  - Fit it in `statsmodels` `MixedLM` with `groups=query`. It supports random intercepts and slopes and REML/ML, and exposes `cov_re` and `scale`. It handles "most non-crossed random effects models", and crossed effects only by treating the whole dataset as one group ([docs](https://www.statsmodels.org/stable/mixed_linear.html)). One random intercept per query is exactly the non-crossed case it handles well.
- **Fixed-effects alternative.** `linearmodels` `PanelOLS(entity_effects=True).fit(cov_type="clustered", cluster_entity=True)` reports `rsquared_within`, `rsquared_between` and `rsquared_overall` ([model](https://bashtage.github.io/linearmodels/panel/panel/linearmodels.panel.model.PanelOLS.html), [fit](https://bashtage.github.io/linearmodels/panel/panel/linearmodels.panel.model.PanelOLS.fit.html), [results](https://bashtage.github.io/linearmodels/panel/panel/linearmodels.panel.results.PanelEffectsResults.html)).
- **Pitfalls.**
  - Queries where every condition gets the same retrieval metric (e.g., all hit rank 1) add no within-query information. Report how many queries have within-query spread.
  - Do not add condition fixed effects to these models: they would absorb exactly the embedding-model variation the thesis is about. (My reasoning.)

### 3. Explained variance per retrieval metric

- **Nakagawa & Schielzeth R².** R²_m = σ²_f / (σ²_f + σ²_α + σ²_ε) and R²_c = (σ²_f + σ²_α) / (σ²_f + σ²_α + σ²_ε). The extension covers random slopes and GLMMs. For a logit model the residual variance is π²/3 ≈ 3.29, so latent-scale R² values are not comparable with R² from linear models ([Nakagawa, Johnson & Schielzeth 2017, J R Soc Interface 14:20170213](https://pmc.ncbi.nlm.nih.gov/articles/PMC5636267), restating the 2013 [Methods Ecol Evol 4:133–142](https://doi.org/10.1111/j.2041-210x.2012.00261.x) definitions).
  - statsmodels computes neither R² nor ICC ([docs](https://www.statsmodels.org/stable/mixed_linear.html)). Compute them by hand: σ²_f = var(Xβ̂), σ²_α = `cov_re`, σ²_ε = `scale`. In R, `performance::r2_nakagawa` does it ([reference](https://easystats.github.io/performance/reference/r2_nakagawa.html)).
- **Report three R² values per metric**, each from its own single-predictor model:
  1. pooled R² (= r² at trial level);
  2. within-query R² (= r_rm², by the rmcorr formula above; equivalently `rsquared_within`);
  3. marginal R² from the random-intercept model.
- **Report the ICC as context.** The ICC of an intercept-only model (answer quality) shows how much variance is query difficulty. A within-query R² can explain at most the remaining (1 − ICC) of total variance, which is the part embedding-model choice can reach.
- **Don't fit all three metrics in one model.** They are functions of the same ranking and highly collinear (§1). To say "metric A predicts better than metric B", report the paired query-bootstrap CI of R²_A − R²_B, computed on the same resamples.
- **Binary or ordinal answer quality.** Use linear models on the metric's own scale for the primary analysis, so R² stays comparable across generation metrics. A logistic mixed model (GLMM) serves only as a robustness check. (My recommendation, following the π²/3 point above.)

### 4. Pairwise tests between conditions, and multiple comparisons

- **The design is paired by query.** Each query contributes one difference per pair of conditions, and differences are independent across queries. Ordinary paired tests are therefore valid. This assumes one trial per query × condition; repeated generations would add a nesting level.
- **Which paired test.**
  - "There is little practical difference between the randomization, bootstrap, and t tests". Wilcoxon and sign tests "should be discontinued". "A test should test the same statistic that a researcher reports" ([Smucker, Allan & Carterette 2007, CIKM](https://dl.acm.org/doi/10.1145/1321440.1321528); read via the [CIIR PDF](https://maroo.cs.umass.edu/getpdf.php?id=744)).
  - The t-test and the permutation test "maintain the Type I error rate at the α level", and the t-test is the top recommendation. The permutation test "can accommodate other test statistics besides the mean". The bootstrap-shift test "shows a systematic bias towards small p-values" ("large sample sizes tend to correct this effect"), and the authors propose discontinuing it ([Urbano, Lima & Hanjalic 2019, SIGIR](https://arxiv.org/abs/1905.11096)).
  - The Wilcoxon test "easily loses control of its Type I error rate in IR settings" ([Urbano 2026, SIGIR](https://arxiv.org/abs/2604.25349)). But Otero, Parapar & Barreiro find Wilcoxon + BH holds α with the best power in multi-system comparisons ([ECIR 2025](https://arxiv.org/abs/2501.03930)). The debate is live, and it is safest to avoid Wilcoxon.
- **Implementation.**
  - `scipy.stats.permutation_test(..., permutation_type="samples")` is the paired sign-flip test. It defaults to 9,999 resamples, runs exact when feasible, adds +1 to the counts, and its two-sided p-value is twice the smaller one-sided p ([docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)).
  - `ranx.compare` offers Fisher randomization (the default, 1,000 permutations), a paired t-test and Tukey's HSD, with `max_p` defaulting to 0.01. It takes only `Qrels`/`Run` objects, so it can test retrieval metrics but not generation metrics, and it documents no Holm/BH correction ([docs](https://amenra.github.io/ranx/compare/)). Set both defaults explicitly.
- **Multiple comparisons.** 11 retriever conditions give 55 pairs per metric (45 among embedding models alone).
  - Holm's procedure controls the family-wise error rate for any combination of true hypotheses ([Holm 1979, Scand J Stat 6:65–70](https://www.semanticscholar.org/paper/A-Simple-Sequentially-Rejective-Multiple-Test-Holm/b0ebbcf713b3ddf3f94325bc58dc39ff76fdc412)).
  - `statsmodels.stats.multitest.multipletests` offers `holm`, `fdr_bh` (Benjamini–Hochberg) and `fdr_by`, among others. **Its default is `hs` (Holm–Šidák), so pass `method="holm"` explicitly** ([docs](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html)).
  - Define one family per metric, pre-registered in the analysis plan.
- **Effect sizes.** Report the paired query-bootstrap CI of each mean difference next to the p-value.

### 5. Confidence intervals for headroom shares

- **Estimand.** H_c = (Q̄_c − Q̄_NC) / (Q̄_O − Q̄_NC), a ratio of means over the same queries, computed separately per generation metric. Do not average per-query ratios: a query's own headroom is often 0 or negative (the generator already knows the answer, or Oracle fails), which leaves its ratio undefined. H_c < 0 (context hurts) and H_c > 1 are legitimate values. (My reasoning, following the headroom definition in [CONTEXT.md](https://github.com/LorexGitHub/retrieval-arena/blob/main/CONTEXT.md).)
- **CI.** Resample queries jointly for all conditions, then recompute all three means and the ratio. Use `scipy.stats.bootstrap` with `paired=True` over per-condition arrays indexed by query, with BCa by default ([docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)). BCa and the related intervals aim "to improve by an order of magnitude upon the accuracy of the standard intervals" ([DiCiccio & Efron 1996, Stat Sci 11(3):189–228](https://projecteuclid.org/journals/statistical-science/volume-11/issue-3/Bootstrap-confidence-intervals/10.1214/ss/1032280214.full)). Show percentile CIs alongside.
- **Guard against a small denominator.** Report the headroom's own CI first. Ratio intervals become unstable when the denominator's CI approaches 0. The classical analytic alternative is Fieller's interval ([Fieller 1954, JRSS B 16(2):175–185](https://academic.oup.com/jrsssb/article/16/2/175/7026708)). von Luxburg & Franz give a geometric construction that "coincide[s] with the standard Fieller confidence sets" under normality, plus a conservative bootstrap variant for ratios ([Statistica Sinica 19(3), 2009](https://arxiv.org/abs/0711.0198)).
- **Comparing two conditions needs no new test.** H_A − H_B = (Q̄_A − Q̄_B) / headroom, and the denominator is shared. The difference in headroom share therefore has the same sign and significance as the paired answer-quality test in §4, and its CI comes from the same bootstrap. (Algebra.)

### 6. Locating a saturation point

- **Three obstacles.**
  1. *Discrete support.* With one gold chunk, trial-level MRR@k and NDCG@k take only k+1 values, and Hit Rate@k takes two (§1). A breakpoint can only be placed between adjacent support points, and fitting a breakpoint to k+1 x-values is weakly identified.
  2. *Confounding by query difficulty* (§2).
  3. *"No measurable improvement" is not "not significant".* Claiming it needs an equivalence test.

  Fitting a condition-level curve (~11 points) reintroduces the n = number-of-embedding-models problem the exposé wants to avoid, so use it for plotting only.
- **Equivalence testing (TOST).** Rejecting effects beyond the equivalence bounds lets one "act as if the true effect is close enough to zero". Equivalence holds when the 90% CI lies inside the bounds. Bounds must be set a priori; absent theory, set them to "the smallest effect size they have sufficient power to detect". TOST also works for correlations ([Lakens 2017, SPPS 8(4):355–362](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/)). `pingouin.tost(x, y, bound, paired=True)` gives a paired t-based TOST ([docs](https://pingouin-stats.org/generated/pingouin.tost.html)). The query-bootstrap 90% CI of the paired difference, checked against ±SESOI, is the resampling equivalent.
- **Recommended (primary).**
  1. Compute mean answer quality at each distinct retrieval level: rank of the first gold chunk 1…k, or "missed".
  2. Adjust for the query (query-centred outcome, or a random-intercept model) and attach query-bootstrap CIs.
  3. Draw the monotone curve with isotonic regression. `sklearn` `IsotonicRegression` uses PAVA, supports `sample_weight`, and provides no inference ([docs](https://scikit-learn.org/stable/modules/generated/sklearn.isotonic.IsotonicRegression.html)).
  4. The saturation level is the lowest retrieval level whose answer quality is TOST-equivalent to the top level (gold chunk at rank 1).
- **When the predictor is near-continuous** (many multi-gold queries, or averages over several gold chunks), use segmented regression. Muggeo's linearisation estimates break-points as model parameters within any linear predictor ([Muggeo 2003, Stat Med 22:3055–3071](https://onlinelibrary.wiley.com/doi/10.1002/sim.1545)).
  - `piecewise-regression` implements Muggeo's algorithm with a Davies test for "existence of at least 1 breakpoint", bootstrap restarting, and BIC model selection for the number of breakpoints ([docs](https://piecewise-regression.readthedocs.io/en/latest/); [Pilgrim 2021, JOSS](https://joss.theoj.org/papers/10.21105/joss.03859)).
  - It documents no support for clustered data or random effects. Its CIs therefore ignore nesting: use query-bootstrap CIs for the breakpoint and fit on query-centred data.
- **LOESS is a visual check only.** `statsmodels` `lowess` (defaults frac = 2/3, 3 robustifying iterations; [Cleveland 1979](https://www.statsmodels.org/stable/generated/statsmodels.nonparametric.smoothers_lowess.lowess.html)) returns no CIs or inference, and its bandwidth changes the apparent plateau.

### 7. TypeScript vs Python

- **simple-statistics** has `sampleCorrelation`, `sampleRankCorrelation`, `linearRegression`, `rSquared`, `tTest`, `tTestTwoSample` and `wilcoxonRankSum` ([docs](https://simple-statistics.github.io/docs/)). It has no bootstrap CI, no multiple-comparison correction and no mixed models. Its `permutationTest` pools and shuffles two *independent* samples, so it is not paired ([source](https://raw.githubusercontent.com/simple-statistics/simple-statistics/main/src/permutation_test.js)).
- **jStat** has `corrcoeff`, `spearmancoeff`, `ttest` and `anovaftest`. Its docs list no Kendall τ, OLS regression, bootstrap, permutation test, correction or mixed models ([docs](https://jstat.github.io/all.html)).
- **Conclusion.** Everything recommended above exists in Python; almost none of it exists in TypeScript. The statistics belong in a Python notebook. R's lme4 (via pymer4) is optional; it needs an R installation, which I could not verify from pymer4's docs (install page 404).

## Implications for the map

- **"What is the analysis plan?"** Adopt the query as the resampling unit, and pre-register:
  - two estimands: pooled vs within-query association (rmcorr and the within-between model), with the ICC reported;
  - the per-metric R² triple and paired ΔR² CIs;
  - paired randomization tests with Holm per metric family;
  - headroom shares with joint-bootstrap BCa CIs;
  - saturation as level-wise TOST against the top retrieval level, with an **a-priori SESOI**;
  - anchors excluded from the correlation analyses;
  - inference stated as conditional on the embedding-model roster.

  It should also record the **amendment**: bootstrap for CIs, randomization test for p-values.
- **"How is answer quality scored?"** Graded or continuous generation metrics give the correlations and saturation analysis more resolution than binary correctness. The SESOI needs a meaningful unit, for example the judge's disagreement with human annotations. One scored generation per trial keeps the nesting at two levels; repeated generations or judge calls add a third, which the bootstrap handles by resampling queries only.
- **"What is the harness architecture?"** The TypeScript harness writes a long-format trial table (CSV/Parquet) with one row per trial: `query_id`, `condition`, each retrieval and generation metric, rank of the first gold chunk, number of gold chunks, and gold chunks found in the top-k. A Python notebook does all inference; no statistics in TypeScript beyond sanity checks.
- **"What k, metric cutoffs, prompt and answer format does every trial use?"** k sets the support of MRR@k and NDCG@k, and therefore how fine the saturation analysis can resolve. The metric cutoff should equal the number of chunks the generator sees. With single-gold queries, MRR@k and NDCG@k are rank-redundant (§1).
- **Pilot ticket** ("Pilot: do shortlisted datasets give retrieval spread and headroom?"): it should also record the ICC, the within-query spread of the retrieval metrics, and the SD of paired differences, as inputs to the power argument below.

## Open questions and surprises

- **Is ~500 queries enough?** Unresolved. Sakai's topic set size design gives sample sizes from the paired t-test, one-way ANOVA or a target CI width ([Sakai 2016, Inf Retrieval J 19(3):256–283](https://dl.acm.org/doi/10.1007/s10791-015-9273-z)). For correlations, a simulation from pilot variance estimates is the defensible route. This needs a ticket or at least a paragraph in "What is the analysis plan?".
- **Surprise:** with one gold chunk, MRR@k and NDCG@k give identical rank correlations (§1). Whether "which retrieval metric predicts best" can have a non-trivial answer depends on how many queries have several gold chunks (dataset ticket).
- **Surprise:** statsmodels' `multipletests` defaults to Holm–Šidák, and ranx to `max_p = 0.01`. Set both explicitly.
- **Live IR debate:** Wilcoxon + BH ([Otero et al. 2025](https://arxiv.org/abs/2501.03930)) vs "stop using Wilcoxon" ([Urbano 2026](https://arxiv.org/abs/2604.25349)). Both camps accept the t-test and the randomization test.
- **Scope question for the analysis plan:** is the saturation point about trial-level retrieval quality (the gold chunk's rank) or about embedding-model-level mean retrieval quality? Only the former has enough data points. The exposé's wording fits both readings.
- **Incomplete gold annotation** (map fog "Relevance beyond the gold chunk") biases retrieval metrics downwards for trials that retrieved unannotated answer-bearing chunks. That attenuates every correlation here.

### Not verified from a primary source

- The Nakagawa & Schielzeth 2013 paper itself (Wiley returned 403). Its definitions are taken from the authors' 2017 open-access restatement.
- Efron's original BCa paper (1987) and an explicit "second-order accurate" statement. The DiCiccio & Efron abstract only says "by an order of magnitude".
- The original Benjamini & Hochberg 1995 paper. Only statsmodels' description of `fdr_bh` was read.
- pymer4's installation requirements (docs page 404).
- Whether R `segmented` supports mixed models.
- The resampling scheme used by the rmcorr R package's bootstrap.
- That Fieller intervals can be unbounded. This is a standard result, but the abstracts read do not state it.
