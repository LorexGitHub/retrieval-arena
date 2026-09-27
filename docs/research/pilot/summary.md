# Pilot probe summary

## repliqa4

### Retrieval (1,000 sampled queries, exact search, 95% query-bootstrap CIs)

| Retriever | Hit@5 | MRR@10 | NDCG@10 | corpus embed |
|---|---|---|---|---|
| bm25 | 0.940 [0.925, 0.955] | 0.881 [0.864, 0.898] | 0.879 [0.863, 0.895] | n/a |
| minilm-l6 | 0.708 [0.679, 0.736] | 0.577 [0.551, 0.605] | 0.614 [0.589, 0.638] | 5.0 min (52.7/s) |
| bge-small | 0.756 [0.727, 0.783] | 0.620 [0.594, 0.646] | 0.658 [0.633, 0.681] | 14.3 min (18.3/s) |
| bge-base | 0.787 [0.762, 0.813] | 0.668 [0.643, 0.693] | 0.696 [0.671, 0.719] | 49.6 min (5.3/s) |

- Within-query SD of NDCG@10 across 4 retrievers (mean over queries): 0.222
- Queries where every retriever agrees on Hit@5: 60.1% (all hit: 56.9%)

### Generation (50 queries, stand-in generator qwen3.5:9b, reference-based cheap metrics)

| Condition | containment | token recall |
|---|---|---|
| no_context | 0.000 [0.000, 0.000] | 0.150 [0.100, 0.206] |
| oracle | 0.220 [0.120, 0.340] | 0.633 [0.544, 0.715] |
| bm25 | 0.240 [0.120, 0.360] | 0.633 [0.545, 0.718] |
| minilm-l6 | 0.180 [0.080, 0.300] | 0.519 [0.417, 0.614] |
| bge-small | 0.220 [0.120, 0.340] | 0.582 [0.485, 0.674] |
| bge-base | 0.200 [0.100, 0.320] | 0.501 [0.406, 0.605] |
- Headroom (Oracle − No-Context), containment: 0.220 [0.100, 0.340]
  - headroom share bm25: 1.09
  - headroom share minilm-l6: 0.82
  - headroom share bge-small: 1.00
  - headroom share bge-base: 0.91
- Headroom (Oracle − No-Context), token_recall: 0.483 [0.381, 0.583]
  - headroom share bm25: 1.00
  - headroom share minilm-l6: 0.76
  - headroom share bge-small: 0.89
  - headroom share bge-base: 0.73
- ICC(1) of token recall by query across 6 conditions: 0.26
- SD of paired token-recall differences bge-base − minilm-l6: 0.398
- SD of paired token-recall differences bge-small − minilm-l6: 0.394
- SD of paired token-recall differences minilm-l6 − bm25: 0.327
- Identical output on rerun (temperature 0, seed 42): 100.0% of 40
- Throughput: prompt 376 tok/s, generation 34 tok/s; mean wall 3.9 s/call; mean context prompt 1309 tokens

## mirage

### Retrieval (1,000 sampled queries, exact search, 95% query-bootstrap CIs)

| Retriever | Hit@5 | MRR@10 | NDCG@10 | corpus embed |
|---|---|---|---|---|
| bm25 | 0.712 [0.683, 0.740] | 0.571 [0.545, 0.597] | 0.602 [0.578, 0.627] | n/a |
| minilm-l6 | 0.818 [0.792, 0.841] | 0.646 [0.622, 0.670] | 0.678 [0.657, 0.700] | 12.6 min (48.9/s) |
| bge-small | 0.905 [0.887, 0.923] | 0.771 [0.749, 0.792] | 0.787 [0.768, 0.806] | 32.0 min (19.2/s) |

- Within-query SD of NDCG@10 across 3 retrievers (mean over queries): 0.213
- Queries where every retriever agrees on Hit@5: 66.8% (all hit: 62.2%)

### Generation (50 queries, stand-in generator qwen3.5:9b, reference-based cheap metrics)

| Condition | containment | token recall |
|---|---|---|
| no_context | 0.040 [0.000, 0.100] | 0.121 [0.055, 0.193] |
| oracle | 0.880 [0.780, 0.960] | 0.974 [0.944, 0.998] |
| bm25 | 0.680 [0.560, 0.800] | 0.743 [0.620, 0.850] |
| minilm-l6 | 0.740 [0.600, 0.860] | 0.790 [0.677, 0.887] |
| bge-small | 0.740 [0.620, 0.860] | 0.793 [0.680, 0.893] |
- Headroom (Oracle − No-Context), containment: 0.840 [0.720, 0.940]
  - headroom share bm25: 0.76
  - headroom share minilm-l6: 0.83
  - headroom share bge-small: 0.83
- Headroom (Oracle − No-Context), token_recall: 0.853 [0.774, 0.920]
  - headroom share bm25: 0.73
  - headroom share minilm-l6: 0.78
  - headroom share bge-small: 0.79
- ICC(1) of token recall by query across 5 conditions: 0.02
- SD of paired token-recall differences bge-small − minilm-l6: 0.467
- SD of paired token-recall differences minilm-l6 − bm25: 0.470
- Identical output on rerun (temperature 0, seed 42): 97.5% of 40
- Throughput: prompt 367 tok/s, generation 34 tok/s; mean wall 3.0 s/call; mean context prompt 1188 tokens

## Workload extrapolation (measured throughput, same-size judge)

- 6.5k generations (1.5k in / 100 out): 12.6 h
- 20k judge calls (2k in / 200 out): 62.5 h
