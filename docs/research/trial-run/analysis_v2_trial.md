# Analysis v2: predictive validity of retrieval metrics

Runs the pre-registered plan (docs/spec-v2.md §9 → docs/evaluation-design.md §5) on `data/v2/<dataset>/trials.parquet`.
Run once per dataset: set `DATASET` below. Primary outcome: `judge_correct`. Everything resamples queries.


```python
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.cwd().parent))
from arena import stats, config

DATASET = "repliqa"          # or "mirage"
OUTCOME = stats.PRIMARY      # "judge_correct"; sensitivity: "token_recall", "containment", "semantic_similarity"
N_BOOT = 5000
df = pd.read_parquet(config.DATA_DIR / DATASET / "trials.parquet")
print(len(df), "trials,", df.query_id.nunique(), "queries,", df.condition.nunique(), "conditions")
print("judge status:", df.judge_status.value_counts().to_dict())
```

    1050 trials, 150 queries, 7 conditions
    judge status: {'ok': 1050}
    

## 1. Retrieval and answer quality per condition (thesis §7.1–7.2)


```python
tab = stats.condition_table(df, ["hit@5", "mrr@5", "ndcg@5", "precision@5", "judge_correct", "token_recall", "abstained"], n_boot=2000)
tab["cell"] = tab.apply(lambda r: f"{r['mean']:.3f} [{r.ci95[0]:.3f}, {r.ci95[1]:.3f}]", axis=1)
tab.pivot(index="condition", columns="metric", values="cell")
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>metric</th>
      <th>abstained</th>
      <th>hit@5</th>
      <th>judge_correct</th>
      <th>mrr@5</th>
      <th>ndcg@5</th>
      <th>precision@5</th>
      <th>token_recall</th>
    </tr>
    <tr>
      <th>condition</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>bge-base</th>
      <td>0.007 [0.000, 0.020]</td>
      <td>0.833 [0.773, 0.887]</td>
      <td>0.800 [0.740, 0.860]</td>
      <td>0.688 [0.621, 0.754]</td>
      <td>0.679 [0.620, 0.738]</td>
      <td>0.183 [0.167, 0.199]</td>
      <td>0.592 [0.540, 0.644]</td>
    </tr>
    <tr>
      <th>bge-small</th>
      <td>0.000 [0.000, 0.000]</td>
      <td>0.820 [0.760, 0.880]</td>
      <td>0.800 [0.733, 0.867]</td>
      <td>0.684 [0.619, 0.744]</td>
      <td>0.675 [0.613, 0.733]</td>
      <td>0.176 [0.160, 0.191]</td>
      <td>0.590 [0.539, 0.638]</td>
    </tr>
    <tr>
      <th>bm25</th>
      <td>0.000 [0.000, 0.000]</td>
      <td>0.940 [0.900, 0.973]</td>
      <td>0.913 [0.867, 0.953]</td>
      <td>0.880 [0.834, 0.922]</td>
      <td>0.854 [0.809, 0.894]</td>
      <td>0.209 [0.196, 0.223]</td>
      <td>0.654 [0.605, 0.700]</td>
    </tr>
    <tr>
      <th>minilm-l12</th>
      <td>0.020 [0.000, 0.047]</td>
      <td>0.527 [0.447, 0.607]</td>
      <td>0.513 [0.433, 0.593]</td>
      <td>0.422 [0.351, 0.497]</td>
      <td>0.400 [0.333, 0.470]</td>
      <td>0.111 [0.093, 0.128]</td>
      <td>0.418 [0.364, 0.475]</td>
    </tr>
    <tr>
      <th>minilm-l6</th>
      <td>0.013 [0.000, 0.033]</td>
      <td>0.773 [0.713, 0.840]</td>
      <td>0.720 [0.653, 0.793]</td>
      <td>0.583 [0.517, 0.650]</td>
      <td>0.600 [0.539, 0.664]</td>
      <td>0.164 [0.149, 0.180]</td>
      <td>0.559 [0.506, 0.613]</td>
    </tr>
    <tr>
      <th>no_context</th>
      <td>0.007 [0.000, 0.020]</td>
      <td>NaN</td>
      <td>0.227 [0.160, 0.293]</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.147 [0.118, 0.178]</td>
    </tr>
    <tr>
      <th>oracle</th>
      <td>0.007 [0.000, 0.020]</td>
      <td>NaN</td>
      <td>0.960 [0.927, 0.987]</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.675 [0.629, 0.719]</td>
    </tr>
  </tbody>
</table>
</div>



## 2. TF1: headroom shares (§5.2)


```python
h = stats.headroom(df, OUTCOME, n_boot=N_BOOT)
print(f"headroom {h['headroom']:.3f} {np.round(h['headroom_ci95'],3)}  (n={h['n_queries']})")
print(f"spread S = {h['spread_S']:.3f} {np.round(h['spread_ci95'],3)}  best={h['best']} worst={h['worst']}")
print(f"residual gap 1-H_best = {h['residual_gap']:.3f} {np.round(h['residual_gap_ci95'],3)};  BM25 share {h['bm25_share']:.3f}")
print(f"practically irrelevant if S < SESOI/headroom = {stats.SESOI / h['headroom']:.3f}")
```

    headroom 0.733 [0.66  0.807]  (n=150)
    spread S = 0.391 [0.291 0.53 ]  best=bge-base worst=minilm-l12
    residual gap 1-H_best = 0.218 [0.123 0.282];  BM25 share 0.936
    practically irrelevant if S < SESOI/headroom = 0.068
    


```python
# Forest plot: headroom share per retriever condition (0 = No-Context, 1 = Oracle)
INK, MUTED, SERIES, GRID = "#0b0b0b", "#52514e", "#2a78d6", "#e6e5e0"
order = sorted(h["share"], key=h["share"].get)
fig, ax = plt.subplots(figsize=(6.4, 0.38 * len(order) + 1.2))
for i, c in enumerate(order):
    lo, hi = h["share_ci95"][c]
    ax.plot([lo, hi], [i, i], color=SERIES, lw=2, solid_capstyle="round")
    ax.plot(h["share"][c], i, "o", ms=8, color=SERIES, mec="white", mew=2)
for x, lab in ((0, "No-Context"), (1, "Oracle")):
    ax.axvline(x, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.text(x, -0.9, lab, color=MUTED, ha="center", va="top", fontsize=9)
ax.set_yticks(range(len(order)), order, color=INK); ax.set_ylim(-1.4, len(order) - 0.5)
ax.set_xlabel(f"headroom share ({OUTCOME}), 95% query-bootstrap CI", color=MUTED)
ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.set_title(f"Headroom share per condition: {DATASET}", loc="left", color=INK)
plt.tight_layout(); fig.savefig(config.DATA_DIR / DATASET / "fig_headroom.pdf")
```


    
![png](analysis_v2_trial_files/analysis_v2_trial_6_0.png)
    


## 3. Pairwise comparison of embedding models (§4.2): Holm over 45 pairs, SESOI 0.05


```python
pw = stats.pairwise(df, OUTCOME, n_boot=N_BOOT)
pw.round(4).sort_values("p_holm")
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>A</th>
      <th>B</th>
      <th>n</th>
      <th>mean_diff</th>
      <th>p</th>
      <th>ci95</th>
      <th>ci90</th>
      <th>p_holm</th>
      <th>verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>bge-base</td>
      <td>minilm-l12</td>
      <td>150</td>
      <td>0.2867</td>
      <td>0.0001</td>
      <td>[0.2, 0.37333333333333335]</td>
      <td>[0.21333333333333335, 0.36]</td>
      <td>0.0006</td>
      <td>A better</td>
    </tr>
    <tr>
      <th>3</th>
      <td>bge-small</td>
      <td>minilm-l12</td>
      <td>150</td>
      <td>0.2867</td>
      <td>0.0001</td>
      <td>[0.2, 0.37333333333333335]</td>
      <td>[0.21333333333333335, 0.36]</td>
      <td>0.0006</td>
      <td>A better</td>
    </tr>
    <tr>
      <th>5</th>
      <td>minilm-l12</td>
      <td>minilm-l6</td>
      <td>150</td>
      <td>-0.2067</td>
      <td>0.0001</td>
      <td>[-0.29333333333333333, -0.12]</td>
      <td>[-0.28, -0.13299999999999879]</td>
      <td>0.0006</td>
      <td>B better</td>
    </tr>
    <tr>
      <th>2</th>
      <td>bge-base</td>
      <td>minilm-l6</td>
      <td>150</td>
      <td>0.0800</td>
      <td>0.0679</td>
      <td>[0.0, 0.16]</td>
      <td>[0.013333333333333334, 0.14666666666666667]</td>
      <td>0.1782</td>
      <td>A non-inferior</td>
    </tr>
    <tr>
      <th>4</th>
      <td>bge-small</td>
      <td>minilm-l6</td>
      <td>150</td>
      <td>0.0800</td>
      <td>0.0594</td>
      <td>[0.006666666666666667, 0.15333333333333332]</td>
      <td>[0.013333333333333334, 0.14666666666666667]</td>
      <td>0.1782</td>
      <td>A non-inferior</td>
    </tr>
    <tr>
      <th>0</th>
      <td>bge-base</td>
      <td>bge-small</td>
      <td>150</td>
      <td>0.0000</td>
      <td>1.0000</td>
      <td>[-0.06666666666666667, 0.06666666666666667]</td>
      <td>[-0.05333333333333334, 0.05333333333333334]</td>
      <td>1.0000</td>
      <td>inconclusive</td>
    </tr>
  </tbody>
</table>
</div>




```python
pw.verdict.value_counts()
```




    verdict
    A better          2
    A non-inferior    2
    inconclusive      1
    B better          1
    Name: count, dtype: int64



## 4. HF: do retrieval metrics predict answer quality? (§5.1, retriever conditions only)


```python
metrics_ = ["hit@5", "mrr@5", "ndcg@5", "precision@5"]
pv = pd.DataFrame([stats.predictive_validity(df, m, OUTCOME, n_boot=2000) for m in metrics_])
cols = ["metric", "n_queries", "pearson_r", "pearson_r_ci95", "kendall_tau_b", "r_rm", "r_rm_ci95",
        "R2_pooled", "R2_within", "beta_within", "beta_within_ci95", "beta_between", "beta_between_ci95",
        "icc1_outcome", "share_queries_metric_varies"]
pv[cols].round(3)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>metric</th>
      <th>n_queries</th>
      <th>pearson_r</th>
      <th>pearson_r_ci95</th>
      <th>kendall_tau_b</th>
      <th>r_rm</th>
      <th>r_rm_ci95</th>
      <th>R2_pooled</th>
      <th>R2_within</th>
      <th>beta_within</th>
      <th>beta_within_ci95</th>
      <th>beta_between</th>
      <th>beta_between_ci95</th>
      <th>icc1_outcome</th>
      <th>share_queries_metric_varies</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>hit@5</td>
      <td>150</td>
      <td>0.825</td>
      <td>[0.7481796974930591, 0.8945539914745037]</td>
      <td>0.825</td>
      <td>0.844</td>
      <td>[0.7735842224179862, 0.9053230840808137]</td>
      <td>0.681</td>
      <td>0.713</td>
      <td>0.860</td>
      <td>[0.7818082463984081, 0.9302884615384621]</td>
      <td>0.865</td>
      <td>[0.7561172634139076, 0.9593128113082005]</td>
      <td>0.225</td>
      <td>0.573</td>
    </tr>
    <tr>
      <th>1</th>
      <td>mrr@5</td>
      <td>150</td>
      <td>0.687</td>
      <td>[0.6059269761081726, 0.7558494373326072]</td>
      <td>0.633</td>
      <td>0.701</td>
      <td>[0.628372198809896, 0.7604729319817327]</td>
      <td>0.472</td>
      <td>0.491</td>
      <td>0.727</td>
      <td>[0.6410812823970221, 0.8002106855957315]</td>
      <td>0.655</td>
      <td>[0.5311690176605505, 0.7655916576412184]</td>
      <td>0.225</td>
      <td>0.787</td>
    </tr>
    <tr>
      <th>2</th>
      <td>ndcg@5</td>
      <td>150</td>
      <td>0.740</td>
      <td>[0.6579411433292518, 0.8057950676958642]</td>
      <td>0.609</td>
      <td>0.777</td>
      <td>[0.7097233936984316, 0.8299156219141389]</td>
      <td>0.548</td>
      <td>0.604</td>
      <td>0.870</td>
      <td>[0.7879448802218415, 0.9417537364599304]</td>
      <td>0.704</td>
      <td>[0.5699930458768757, 0.8193898522337049]</td>
      <td>0.225</td>
      <td>0.820</td>
    </tr>
    <tr>
      <th>3</th>
      <td>precision@5</td>
      <td>150</td>
      <td>0.734</td>
      <td>[0.6605206669466426, 0.8041022959293489]</td>
      <td>0.744</td>
      <td>0.812</td>
      <td>[0.7415656321818004, 0.871344558728547]</td>
      <td>0.539</td>
      <td>0.659</td>
      <td>3.610</td>
      <td>[3.164673867798867, 4.058583558946587]</td>
      <td>2.448</td>
      <td>[1.854152375483418, 3.2367180419450703]</td>
      <td>0.225</td>
      <td>0.653</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Step 4: which metric predicts best? ΔR² on the same resamples. MRR and NDCG only differ on multi-gold queries.
print("queries with >1 gold chunk:", (df.groupby("query_id").n_gold.first() > 1).mean().round(3))
stats.compare_metrics(df, metrics_, OUTCOME, n_boot=2000).round(4)
```

    queries with >1 gold chunk: 0.22
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>A</th>
      <th>B</th>
      <th>dR2_pooled</th>
      <th>dR2_pooled_ci95</th>
      <th>dR2_within</th>
      <th>dR2_within_ci95</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>hit@5</td>
      <td>mrr@5</td>
      <td>0.2099</td>
      <td>[0.15094809987762603, 0.26766972181536414]</td>
      <td>0.2220</td>
      <td>[0.15762482507249576, 0.2883168479031017]</td>
    </tr>
    <tr>
      <th>1</th>
      <td>hit@5</td>
      <td>ndcg@5</td>
      <td>0.1339</td>
      <td>[0.0742014977969813, 0.1899283946592427]</td>
      <td>0.1090</td>
      <td>[0.05162968490697798, 0.1643653087682152]</td>
    </tr>
    <tr>
      <th>2</th>
      <td>hit@5</td>
      <td>precision@5</td>
      <td>0.1426</td>
      <td>[0.08557170833018563, 0.19936313193731112]</td>
      <td>0.0535</td>
      <td>[-0.010274654494620901, 0.12150314238891585]</td>
    </tr>
    <tr>
      <th>3</th>
      <td>mrr@5</td>
      <td>ndcg@5</td>
      <td>-0.0760</td>
      <td>[-0.11051251295147851, -0.04241073769531784]</td>
      <td>-0.1129</td>
      <td>[-0.1422555650418978, -0.08183404283254479]</td>
    </tr>
    <tr>
      <th>4</th>
      <td>mrr@5</td>
      <td>precision@5</td>
      <td>-0.0673</td>
      <td>[-0.13833796137060286, -0.0031821389122605724]</td>
      <td>-0.1684</td>
      <td>[-0.2458325470313593, -0.09498172865551818]</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ndcg@5</td>
      <td>precision@5</td>
      <td>0.0087</td>
      <td>[-0.06413781089831287, 0.07686598023796766]</td>
      <td>-0.0555</td>
      <td>[-0.11858274007759118, 0.0061051943475275774]</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Step 5: disattenuation with the judge's test-retest reliability (fill in from judge_validation.json)
RELIABILITY = None   # e.g. 0.9
if RELIABILITY:
    print(pv[["metric", "pearson_r", "r_rm"]].assign(
        r_corrected=pv.pearson_r.map(lambda r: stats.disattenuate(r, RELIABILITY)),
        r_rm_corrected=pv.r_rm.map(lambda r: stats.disattenuate(r, RELIABILITY))).round(3))
```

## 5. TF2: saturation (§5.3)


```python
sat = stats.saturation(df, OUTCOME, k=config.K, n_boot=2000)
print("saturation rank r* =", sat.attrs["saturation_rank"])
sat.round(3)
```

    saturation rank r* = 1
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>level</th>
      <th>n_trials</th>
      <th>mean_adj</th>
      <th>ci95</th>
      <th>isotonic</th>
      <th>diff_vs_rank1</th>
      <th>diff_ci90</th>
      <th>equivalent_to_rank1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>430</td>
      <td>0.867</td>
      <td>[0.8400778017277957, 0.895428465327536]</td>
      <td>0.874</td>
      <td>0.000</td>
      <td>[0.0, 0.0]</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>74</td>
      <td>0.909</td>
      <td>[0.8507408193452954, 0.9675151515151514]</td>
      <td>0.874</td>
      <td>0.042</td>
      <td>[-0.007786772149052119, 0.0931383595792981]</td>
      <td>False</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>32</td>
      <td>0.887</td>
      <td>[0.7715357142857142, 0.9925765765765765]</td>
      <td>0.874</td>
      <td>0.020</td>
      <td>[-0.07621574986345454, 0.10851859280880286]</td>
      <td>False</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>26</td>
      <td>0.888</td>
      <td>[0.7779047619047619, 0.9893333333333333]</td>
      <td>0.874</td>
      <td>0.021</td>
      <td>[-0.07046614208605795, 0.11257114863784044]</td>
      <td>False</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>22</td>
      <td>0.858</td>
      <td>[0.7319222661396573, 0.9893333333333333]</td>
      <td>0.858</td>
      <td>-0.008</td>
      <td>[-0.11758122920086438, 0.10046078161927109]</td>
      <td>False</td>
    </tr>
    <tr>
      <th>5</th>
      <td>miss</td>
      <td>166</td>
      <td>0.312</td>
      <td>[0.25372194000967585, 0.3679958268633538]</td>
      <td>0.312</td>
      <td>-0.555</td>
      <td>[-0.6122312745783235, -0.4958528976289211]</td>
      <td>False</td>
    </tr>
  </tbody>
</table>
</div>




```python
fig, ax = plt.subplots(figsize=(6.4, 3.6))
x = np.arange(len(sat))
lo = [c[0] for c in sat.ci95]; hi = [c[1] for c in sat.ci95]
ax.fill_between(x, lo, hi, color=SERIES, alpha=0.15, lw=0)
ax.plot(x, sat.isotonic, color=SERIES, lw=2)
ax.plot(x, sat.mean_adj, "o", ms=8, color=SERIES, mec="white", mew=2)
ax.set_xticks(x, [str(l) for l in sat.level], color=INK)
ax.set_xlabel("rank of first gold chunk", color=MUTED); ax.set_ylabel(f"{OUTCOME} (query-adjusted)", color=MUTED)
ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_title(f"Answer quality by gold-chunk rank: {DATASET}", loc="left", color=INK)
plt.tight_layout(); fig.savefig(config.DATA_DIR / DATASET / "fig_saturation.pdf")
```


    
![png](analysis_v2_trial_files/analysis_v2_trial_16_0.png)
    


## 6. Sensitivity analyses
- rerun sections 2–5 with `OUTCOME = 'token_recall'` / `'semantic_similarity'`
- MIRAGE: `hit@5_contain` as second relevance label; PopQA slice: `df[df.source == 'popqa']`
- condition level (descriptive, n = 11): Spearman of mean Hit@5 vs mean answer quality


```python
m = df[df.kind != "anchor"].groupby("condition")[["hit@5", OUTCOME]].mean()
from scipy.stats import spearmanr
print(m.round(3)); print("Spearman (n=%d):" % len(m), spearmanr(m["hit@5"], m[OUTCOME]).statistic.round(3))
```

                hit@5  judge_correct
    condition                       
    bge-base    0.833          0.800
    bge-small   0.820          0.800
    bm25        0.940          0.913
    minilm-l12  0.527          0.513
    minilm-l6   0.773          0.720
    Spearman (n=5): 0.975
    
