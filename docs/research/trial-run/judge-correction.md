# Judge-only vs corrected correctness: trial-run/repliqa

Pooled over 150 labelled trials: judge sensitivity 0.978, specificity 0.845. Intervals are normal-approximation 95% CIs.

| condition | judge only (all trials) | human only (labelled trials) | PPI: judge corrected by human labels | Rogan-Gladen |
|---|---|---|---|---|
| oracle | 0.960 [0.929, 0.991] (n=150) | 1.000 [1.000, 1.000] (n=21) | 0.953 [0.917, 0.990] | 0.978 |
| bm25 | 0.913 [0.868, 0.958] (n=150) | 0.857 [0.707, 1.000] (n=21) | 0.812 [0.674, 0.950] | 0.921 |
| bge-small | 0.800 [0.736, 0.864] (n=150) | 0.682 [0.487, 0.876] (n=22) | 0.714 [0.573, 0.855] | 0.783 |
| bge-base | 0.800 [0.736, 0.864] (n=150) | 0.826 [0.671, 0.981] (n=23) | 0.795 [0.653, 0.937] | 0.783 |
| minilm-l6 | 0.720 [0.648, 0.792] (n=150) | 0.524 [0.310, 0.737] (n=21) | 0.586 [0.414, 0.757] | 0.686 |
| minilm-l12 | 0.513 [0.433, 0.593] (n=150) | 0.286 [0.092, 0.479] (n=21) | 0.495 [0.368, 0.622] | 0.435 |
| no_context | 0.227 [0.160, 0.294] (n=150) | 0.095 [0.000, 0.221] (n=21) | 0.303 [0.183, 0.424] | 0.087 |
