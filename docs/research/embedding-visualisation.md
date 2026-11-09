# How should the thesis visualise the embeddings, and is a 3D view worth it?

Researched 2026-11-01 against the papers (arXiv, JMLR, IEEE TVCG, bioRxiv, Distill), the official docs of umap-learn, scikit-learn and Plotly, and the source code of RAGxplorer, Renumics Spotlight, Arize Phoenix and the TensorBoard Embedding Projector. It builds on [professor-feedback.md](professor-feedback.md) §6 and [spec-amendments.md](../spec-amendments.md) §6. The repo facts come from `arena/retrieve.py`, `arena/score.py`, `arena/geometry.py` and the vector cache under `config.CACHE_DIR`. Two small measurements on the cached RepLiQA vectors were run for this file. They are described where they are used.

## Question

The professor suggested "a way to visualise the embeddings". The first pass settled on a linear CKA heatmap between embedding models as the evidence figure and an optional 2D UMAP of one or two questions as an illustration.

David's own picture is different. Reduce the embeddings to 3D and look at a scene in which the query, its gold chunks and the other chunks are visible. He wants to see how close the gold chunks sit to the query, and whether that closeness relates to a correct verdict, also compared with No-Context.

Is that feasible, is it honest, and what should the 0.5–1 page for this item hold?

## Answer

- **The 3D scene is feasible but it lies about the one thing David wants to read from it.** On the cached RepLiQA vectors, the first three principal components keep 13–15 % of the variance. Only 8–10 % of each chunk's ten nearest cosine neighbours are still among its ten nearest in the 3D picture (measured, see Finding 3). Non-linear methods do better locally, but no method keeps all distances.
- **3D adds little over 2D for reading projections.** A coding study of 816 scatterplots found interactive 3D "rarely helps but often hurts" ([Sedlmair et al. 2013][sedlmair]). A later study with metrics and users found 3D projections "bring only limited added-value" over 2D ([Tian et al. 2021][tian]).
- **David's real question has an exact answer without any projection.** For each query and embedding model, take the cosine score of the best gold chunk minus the score of the best non-gold chunk. Plot that margin against the verdict. Recent work finds that score-distribution signals such as the gap between scores predict downstream answer success, while raw score magnitude often does not ([Holdcroft et al., EMNLP 2026][mirage]).
- **Raw cosine values cannot be compared across embedding models.** On the cache, two random RepLiQA chunks have a mean cosine of 0.54 under bge-base and 0.17 under minilm-l6 (measured). Margins must be standardised per model or replaced by ranks.
- **Recommendation: one gold-margin figure with a small exact-radius "pie" of one question as its illustration (path B below).** It keeps David's picture of query, gold and other chunks, makes the distance to the query exact, and links it to the verdict. CKA is already built and drops to one sentence.

## Findings

### 1. What each reduction method keeps, and whether it fits this use

| method | keeps | 3D | cosine | new points into a fitted map |
|---|---|---|---|---|
| PCA | the directions of largest variance, linearly ([sklearn PCA][sk-pca]) | yes | via unit vectors (inference) | yes, `transform` ([sklearn PCA][sk-pca]) |
| t-SNE | local neighbourhoods; cluster sizes and gaps "mean nothing" or "might not mean anything" ([Distill][distill]) | yes, `n_components` ([sklearn t-SNE][sk-tsne]) | any SciPy metric ([sklearn t-SNE][sk-tsne]) | no; only `fit` and `fit_transform` ([sklearn t-SNE][sk-tsne]) |
| UMAP | local structure, with `n_neighbors` trading local against global ([umap params][umap-params]) | yes; "no computational restrictions on embedding dimension" ([McInnes et al.][umap]) | `metric='cosine'` ([umap params][umap-params]) | yes, `transform`, if train and new data share a distribution ([umap transform][umap-transform]) |
| PaCMAP | claims both local and global structure ([PaCMAP repo][pacmap], [Wang et al., JMLR 2021][wang]) | yes, `n_components` | `distance='angular'` | yes, except after a precomputed distance matrix ([PaCMAP repo][pacmap]) |
| TriMap | claims a better global view than t-SNE and UMAP ([TriMap repo][trimap]) | yes, `n_dims` | `'angular'` (or `'cosine'`) | not shown in the README; only `fit_transform` ([TriMap repo][trimap]) |

- **The UMAP-beats-t-SNE claim needs a correction.** The first pass quoted UMAP as preserving "more of the global structure". Kobak and Linderman show that the difference comes from initialisation. UMAP with random initialisation keeps global structure as poorly as t-SNE with random initialisation ([Kobak & Linderman 2019][kobak]).
- **UMAP plots have known artefacts.** UMAP "does not completely preserve density" and "can also create false tears in clusters" ([umap clustering docs][umap-cluster]).
- **Queries may not belong in a map fitted on chunks.** UMAP's `transform` assumes the new data follow the training distribution ([umap transform][umap-transform]). Several roster models encode queries with a different prompt than chunks (`query_prompt` versus `doc_prompt` in `arena/retrieve.py`). Queries may therefore sit in their own region, and their projected position is an extrapolation (inference).
- **Supervised and parametric variants do not fix this.** Supervised UMAP takes labels `y` and pulls the known classes apart ([umap supervised][umap-sup]). Fitting it on gold versus non-gold labels would build the answer into the picture (inference). Parametric UMAP learns a network for new points but needs Keras and TensorFlow ([parametric UMAP][umap-param]), which the project does not use.
- **AlignedUMAP aligns maps that share points** through index relations between datasets ([AlignedUMAP][umap-aligned]). It could in principle put the same chunks under two embedding models side by side. The docs do not show it for different embedding models; that use is untested (inference).

### 2. Does 3D help a reader?

- **Sedlmair, Munzner and Tory** coded 816 scatterplots from 75 datasets, 4 DR methods and 3 plot types. 2D scatterplots are often "good enough", and interactive 3D "rarely helps but often hurts in terms of poorer class separation and usability". If 2D is not good enough, "the most promising approach is to use an alternative DR technique in 2D" ([Sedlmair et al., TVCG 2013][sedlmair]).
- **Tian et al.** compared 2D and 3D projections with quality metrics and a user study. 3D projections "bring only limited added-value atop of the one provided by their 2D counterparts", though some 3D methods revealed extra structure and invited exploration ([Tian et al., Information 2021][tian]).
- **A thesis is printed.** A 3D scene in a PDF is a fixed 2D view of 3D points, so it loses the rotation that is 3D's only advantage (inference). An interactive HTML file (Plotly `scatter_3d` ([Plotly][plotly])) can go into the supplementary material or the defence.

### 3. How much does the picture lie for this data?

- **Trustworthiness** measures how far the k nearest neighbours in the picture are also near in the original space, from 0 to 1. `sklearn.manifold.trustworthiness(X, X_embedded, n_neighbors, metric)` computes it and accepts a metric for the input space ([sklearn trustworthiness][sk-trust]). Continuity, attributed to Venna and Kaski, is the counterpart for true neighbours that the picture loses (not verified, see below). Espadoto et al. survey these and other projection quality metrics ([Espadoto et al., TVCG 2021][espadoto]).
- **Measured on the cache.** For four cached models (minilm-l6, minilm-l12, bge-small, bge-base), 2,000 seeded RepLiQA chunks were projected with PCA, and trustworthiness T(10) was computed against cosine distance with the scikit-learn formula. The share of each chunk's ten cosine nearest neighbours that are also its ten nearest in the picture was counted too. The script was throwaway.

| model | variance in 2 PCs | in 3 PCs | T(10), 2D | T(10), 3D | true 10-NN kept, 3D |
|---|---|---|---|---|---|
| minilm-l6 | 0.115 | 0.154 | 0.736 | 0.804 | 0.085 |
| minilm-l12 | 0.104 | 0.142 | 0.734 | 0.811 | 0.096 |
| bge-small | 0.110 | 0.147 | 0.728 | 0.810 | 0.098 |
| bge-base | 0.095 | 0.128 | 0.724 | 0.790 | 0.081 |

- **What that means.** 3D beats 2D, but a linear 3D view keeps under a tenth of the true neighbourhoods. UMAP or PaCMAP would score higher on local measures; this was not measured because `umap-learn` is not installed. Even then, which chunk looks closest to the query in the picture need not be the chunk the retriever ranked first (inference).
- **The distortion can be reported per figure.** For a per-question scene, report T(k) on the shown points and whether the true top-5 are the five nearest points to the query in the picture (inference). Chari and Pachter argue that strong reduction "inevitably induces significant distortion" ([Chari & Pachter 2023][chari]).

### 4. Existing tools and papers

- **RAGxplorer** fits UMAP with default settings on the chunk embeddings, then projects the query and retrieved chunks into that map with `transform`, and draws them with Plotly in 2D (`x, y` only) ([RAGxplorer source][ragx-proj]). This is the closest match to David's idea. The repository was last pushed in January 2025 ([RAGxplorer][ragx]).
- **Renumics Spotlight** has a "Similarity Map" with UMAP or PCA ([Spotlight source][spot-types]). Its PCA is fixed at `n_components=2` and its UMAP call sets no `n_components`, so it uses UMAP's default of 2 ([Spotlight reduction][spot-red]). A blog claim that it draws 3D maps is not borne out by the code.
- **Arize Phoenix** once had a UMAP point cloud for embeddings. It was removed in v13.0.0 together with the embeddings views ([Phoenix MIGRATION.md][phoenix]).
- **The TensorBoard Embedding Projector** offers PCA, t-SNE and UMAP with 3D components ([Smilkov et al. 2016][projector]). It samples down to 5,000 points for UMAP and 10,000 for t-SNE ([projector source][projector-src]). A full RepLiQA corpus of 15,660 chunks would not all be in a UMAP view (computed from the cache shape).
- **No paper was found that relates a query–gold projection to answer correctness.** Papers that link geometry to answers use scores, not pictures:
  - Cuconasu et al. find that "the retriever's highest-scoring documents that are not directly relevant to the query … negatively impact the effectiveness of the LLM" ([Cuconasu et al., SIGIR 2024][cuconasu]). So the best non-gold chunk matters, not only the gold one.
  - Holdcroft, Abdallah and Jatowt test six zero-cost signals across 11 retrievers and 28 datasets. Score-distribution signals such as Gap@k = s₁ − s_k beat raw magnitude by a factor of 5–10 in gain, and for Qwen2, Nomic and Contriever the raw top score was "anti-correlated with answer success" in their downstream test ([Holdcroft et al., EMNLP 2026][mirage]). Their outcome is the correctness of Qwen3.6-27B answers as judged by GPT-4o.

### 5. The honest alternative: the gold margin

- **The quantity.** For query q under embedding model m, let g be the best cosine score of any gold chunk and n the best score of any non-gold chunk. The margin is g − n. It is positive exactly when a gold chunk is ranked first, and its size says by how much (inference). It is close to Holdcroft et al.'s Gap@k, but anchored on the gold chunk instead of on rank k.
- **Raw cosine is not comparable across models.** Measured on 2,000 seeded chunks per model, the mean cosine between random chunk pairs is 0.535 (sd 0.070) for bge-base, 0.565 for bge-small, 0.168 (sd 0.122) for minilm-l12 and 0.198 for minilm-l6. This is the anisotropy of [professor-feedback.md](professor-feedback.md) §6 in numbers. Steck et al. add that cosine similarities of learned embeddings can be "arbitrary and therefore meaningless" under some regularisations ([Steck et al., WWW 2024][steck]). Three ways to handle it (inference):
  - Divide the margin by the standard deviation of that model's random-pair cosines (per-model z-score). Simple, and it keeps a continuous axis.
  - Standardise within the query, against the scores of the query's own top-100. This also removes queries that are easy for every chunk.
  - Use the first gold rank instead of scores. It is already in `trials.parquet` as `first_gold_rank` and is comparable across models, but it loses the size of the gap.
- **What the repo already has.**
  - `runs/<model>.jsonl` stores, per query, the top 100 chunk ids and their scores (`config.TOP_N = 100`, `arena/retrieve.py`). For every query whose gold chunk is in the top 100, g and n are already on disk.
  - `trials.parquet` holds `first_gold_rank`, `top10_scores` and the panel verdict `judge_correct` per query, condition and generator (`arena/score.py`).
  - Corpus vectors are cached per model as unit-length `.npy` files (15,660 × 384 for minilm-l6). Query vectors are not cached. For gold chunks below rank 100, the queries have to be encoded once more, which is 1,400 short texts per model and dataset, and dotted with the cached gold vectors (inference on cost).
  - Locally the cache holds four models; the main run's caches and runs are on the HPC.
- **The No-Context comparison.** Split each model's points by the No-Context verdict of the same query and generator. Queries the generator already answers without context should show no margin effect (inference). On RepLiQA, whose documents are synthetic, few No-Context answers should be correct, so the split matters more on MIRAGE (inference).
- **This touches the main question.** The margin is a continuous retrieval signal. Showing it next to the verdict is a picture of predictive validity, not a side figure. It must stay descriptive in this item, so it does not compete with the pre-registered metric comparison (inference).

### 6. A "pie" that does not lie about distance

- David's "pie" can be made exact in the one quantity he cares about (inference, own design). Put the query at the centre. Draw each of its top-100 chunks at radius 1 − cosine to the query, which is exact. Only the angle comes from a projection, for example the first two principal components of the chunks' directions after removing the query direction. Gold chunks, the five context chunks and the rest get their own marks.
- Two models side by side (minilm-l6, qwen3-0.6b) show whether the gold chunk sits on the inner ring and how close the best non-gold chunk crowds it. The caption names the verdict under each model and under No-Context.
- A 3D version puts the chunks on nested spheres. It reads worse on paper for the reasons in Finding 2.

## Candidate paths

**A. 3D UMAP scene of the corpus.** UMAP with `n_components=3` and `metric='cosine'` fitted on the RepLiQA chunks of one model; query, gold and top-20 projected in with `transform`; a static view plus an interactive HTML file.
- Shows: David's picture as he imagines it; the topic clusters of the corpus.
- Cannot show: true distances to the query; a comparison between models (each fit has its own layout); any link to correctness beyond one example.
- Cost: about 6–10 hours (new dependency, tuning, rendering), 0.5 page (inference).
- Risk: high. Readers take closeness in the picture as closeness in the model. Queries may land off the chunk cloud. A reviewer who knows Sedlmair et al. will ask why 3D.

**B. Gold-margin figure with a one-question "pie" illustration.** Main panel: per-model standardised gold margin against the verdict, as binned share correct with bootstrap intervals, for a few models across the size range; points split by No-Context verdict. Inset: the exact-radius pie of one question under minilm-l6 and qwen3-0.6b, with the distortion reported. An interactive 3D version of the pie can go into the supplement.
- Shows: whether gold chunks are close to the query and by how much they beat the best distractor; whether that predicts a correct verdict; the same for one question as a picture.
- Cannot show: the global shape of the corpus; how the models' spaces relate to each other.
- Cost: about 8–12 hours, mostly re-encoding queries for gold chunks below rank 100 and the figure; 0.75–1 page (inference).
- Risk: low to medium. The margin has to stay descriptive so it does not become a second, unregistered metric study.

**C. Interactive 3D per-question viewer only.** A Plotly HTML file per example question, with local PCA or UMAP over the query's top-100 chunks and T(k) printed in the title.
- Shows: David's scene for a few questions, with the distortion stated.
- Cannot show: anything across the 1,400 queries; any statistical link to correctness.
- Cost: about 4–6 hours, 0.25 page plus a supplement (inference).
- Risk: medium. It is an anecdote, and the printed thesis only gets a screenshot.

**D. CKA heatmap as already planned.** `arena/geometry.py` and the notebook cell exist; `python -m arena geometry` writes `geometry.json`.
- Shows: which embedding models have similar spaces, beside top-5 overlap and verdict agreement.
- Cannot show: queries, gold chunks or distances at all; it answers a question David did not ask.
- Cost: about 1 hour left; 0.5 page.
- Risk: low. It reads as a technical aside unless verdict agreement tracks CKA.

## Match against the vision

| path | 3D | query, gold and other chunks visible | link to correctness | honest for a thesis | cost |
|---|---|---|---|---|---|
| A. 3D UMAP scene | yes | yes | one example only | weak; distances distorted | 6–10 h, 0.5 p |
| B. Gold margin + pie | in the supplement | yes, in the pie | yes, over all queries | strong; radius exact, margin standardised | 8–12 h, 0.75–1 p |
| C. 3D viewer | yes | yes | a few examples | medium; distortion stated | 4–6 h, 0.25 p |
| D. CKA heatmap | no | no | indirect, via verdict agreement | strong | ~1 h, 0.5 p |

## Recommendation

**Path B, the gold-margin figure with a one-question pie as its illustration.**

- It answers David's actual question, "are gold chunks close to the query, and does closeness predict correctness?", over all queries and not for one hand-picked example.
- It keeps his picture. The pie shows query, gold and other chunks with the distance to the query exact, which no 2D or 3D projection can promise (Finding 3: under a tenth of true neighbourhoods survive a 3D PCA). The 3D version goes into the supplement, where interaction is possible; the printed page stays 2D, as the VIS evidence advises ([Sedlmair et al.][sedlmair], [Tian et al.][tian]).
- It ties the item to the thesis's main question. Score gaps, not raw scores, are what recent work finds predictive of answer success ([Holdcroft et al.][mirage]), and the nearest distractor matters to the generator ([Cuconasu et al.][cuconasu]).
- It fits the budget. Most inputs are on disk; only queries with gold chunks below rank 100 need re-encoding. One figure, 0.75–1 page.
- Path D is already built, so keep `geometry.json` and give CKA one sentence or an appendix table rather than a figure. Path A should be dropped: its cost buys a picture whose central reading, closeness to the query, is the thing it distorts.

## Not verified from a primary source

- How UMAP or PaCMAP in 3D score on trustworthiness for this data. Only PCA was measured; `umap-learn` and `pacmap` are not installed.
- Whether queries actually land outside the chunk cloud in a map fitted on chunks. This is inferred from the prompt asymmetry and the `transform` caveat, not measured.
- Whether TriMap has a `transform` method. Its README shows only `fit_transform`.
- Whether AlignedUMAP works for the same chunks under different embedding models. The docs show it only for slices of one dataset or for parameter changes.
- Kobak & Linderman's peer-reviewed version (Nature Biotechnology 2021). The Nature page redirected to a login; the bioRxiv preprint was read.
- The full text of Tian et al. (MDPI returned 403). The abstract was read on the Utrecht University portal.
- Venna & Kaski's original definitions of trustworthiness and continuity. They were taken from the scikit-learn docs and secondary pages, not from the papers.
- That the Embedding Projector's t-SNE runs in 3D. The source has a `tsneDim` parameter and a 3D path for UMAP; the UI was not run.
- Holdcroft et al. was read on arXiv as an EMNLP 2026 paper; the proceedings version was not checked. Its last 9,000 characters were not read.
- All hour estimates are my own.

## Sources

[sedlmair]: https://www.cs.ubc.ca/labs/imager/tr/2013/ScatterplotEval/
[tian]: https://research-portal.uu.nl/en/publications/quantitative-and-qualitative-comparison-of-2d-and-3d-projection-t/
[mirage]: https://arxiv.org/abs/2609.15578
[cuconasu]: https://arxiv.org/abs/2401.14887
[steck]: https://arxiv.org/abs/2403.05440
[umap]: https://arxiv.org/abs/1802.03426
[umap-params]: https://umap-learn.readthedocs.io/en/latest/parameters.html
[umap-transform]: https://umap-learn.readthedocs.io/en/latest/transform.html
[umap-cluster]: https://umap-learn.readthedocs.io/en/latest/clustering.html
[umap-sup]: https://umap-learn.readthedocs.io/en/latest/supervised.html
[umap-param]: https://umap-learn.readthedocs.io/en/latest/parametric_umap.html
[umap-aligned]: https://umap-learn.readthedocs.io/en/latest/aligned_umap_basic_usage.html
[sk-pca]: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
[sk-tsne]: https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html
[sk-trust]: https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html
[pacmap]: https://github.com/YingfanWang/PaCMAP
[wang]: https://jmlr.org/papers/v22/20-1061.html
[trimap]: https://github.com/eamid/trimap
[kobak]: https://www.biorxiv.org/content/10.1101/2019.12.19.877522v1
[distill]: https://distill.pub/2016/misread-tsne/
[chari]: https://doi.org/10.1371/journal.pcbi.1011288
[espadoto]: https://doi.org/10.1109/TVCG.2019.2944182
[plotly]: https://plotly.com/python/3d-scatter-plots/
[ragx]: https://github.com/gabrielchua/RAGxplorer
[ragx-proj]: https://github.com/gabrielchua/RAGxplorer/blob/main/ragxplorer/projections.py
[spot-types]: https://github.com/Renumics/spotlight/blob/main/src/widgets/SimilarityMap/types.ts
[spot-red]: https://github.com/Renumics/spotlight/blob/main/renumics/spotlight/backend/tasks/reduction.py
[phoenix]: https://github.com/Arize-ai/phoenix/blob/main/MIGRATION.md
[projector]: https://arxiv.org/abs/1611.05469
[projector-src]: https://github.com/tensorflow/tensorboard/blob/master/tensorboard/plugins/projector/vz_projector/data.ts

- Sedlmair, Munzner, Tory. Empirical Guidance on Scatterplot and Dimension Reduction Technique Choices. IEEE TVCG 19(12), 2634–2643, 2013.
- Tian, Zhai, van Steenpaal, Yu, Dimara, Espadoto, Telea. Quantitative and Qualitative Comparison of 2D and 3D Projection Techniques for High-Dimensional Data. Information 12(6), 239, 2021.
- Holdcroft, Abdallah, Jatowt. The Magnitude Mirage: Rethinking Confidence for Reasoning-Intensive Retrieval. EMNLP 2026, arXiv 2609.15578.
- Cuconasu et al. The Power of Noise: Redefining Retrieval for RAG Systems. SIGIR 2024.
- Steck, Ekanadham, Kallus. Is Cosine-Similarity of Embeddings Really About Similarity? WWW 2024 Companion.
- McInnes, Healy, Melville. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv 1802.03426, 2018.
- Wang, Huang, Rudin, Shaposhnik. Understanding How Dimension Reduction Tools Work. JMLR 22, 2021.
- Kobak, Linderman. UMAP does not preserve global structure any better than t-SNE when using the same initialization. bioRxiv 2019.12.19.877522.
- Wattenberg, Viégas, Johnson. How to Use t-SNE Effectively. Distill, 2016.
- Chari, Pachter. The specious art of single-cell genomics. PLOS Computational Biology, 2023.
- Espadoto, Martins, Kerren, Hirata, Telea. Toward a Quantitative Survey of Dimension Reduction Techniques. IEEE TVCG 27(3), 2153–2173, 2021.
- Smilkov, Thorat, Nicholson, Reif, Viégas, Wattenberg. Embedding Projector: Interactive Visualization and Interpretation of Embeddings. NIPS 2016 Workshop on Interpretable ML.

**How the two measurements were made.** For each `.npy` in the local RepLiQA vector cache (minilm-l6, minilm-l12, bge-small, bge-base), with NumPy and seed 0: explained variance from the SVD of 5,000 centred chunk vectors; then 2,000 chunks projected onto their own first 2 or 3 principal components; T(10) with the scikit-learn formula on cosine distance in the input and Euclidean distance in the picture; the share of each chunk's 10 cosine nearest neighbours that stay among its 10 nearest in the picture; and the mean and standard deviation of cosine over all pairs of the 2,000 chunks. The script was throwaway and is not in the repository.
