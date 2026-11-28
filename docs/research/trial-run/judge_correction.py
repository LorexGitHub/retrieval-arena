"""Per-condition correctness three ways: judge only, human labels only, and the judge corrected with the
human labels (prediction-powered inference, Angelopoulos et al. 2023), plus the Rogan-Gladen correction
from the judge's pooled sensitivity and specificity.

    python docs/research/trial-run/judge_correction.py data/trial-run repliqa > docs/research/trial-run/judge-correction.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

data_dir = Path(sys.argv[1])
dataset = sys.argv[2] if len(sys.argv) > 2 else "repliqa"
d = data_dir / dataset
Z = 1.96

trials = pd.read_parquet(d / "trials.parquet")
lab = (pd.read_csv(d / "annotation.csv").merge(pd.read_csv(d / "annotation_key.csv"), on=["item", "set"])
       [["query_id", "condition", "human_correct", "judge_correct"]].dropna())
pos, neg = lab[lab.human_correct == 1], lab[lab.human_correct == 0]
sens, spec = (pos.judge_correct == 1).mean(), (neg.judge_correct == 0).mean()


def interval(est: float, se: float) -> str:
    return f"{est:.3f} [{max(0.0, est - Z * se):.3f}, {min(1.0, est + Z * se):.3f}]"


print(f"# Judge-only vs corrected correctness: {data_dir.name}/{dataset}\n")
print(f"Pooled over {len(lab)} labelled trials: judge sensitivity {sens:.3f}, specificity {spec:.3f}. "
      "Intervals are normal-approximation 95% CIs.\n")
print("| condition | judge only (all trials) | human only (labelled trials) | PPI: judge corrected by human labels | Rogan-Gladen |")
print("|---|---|---|---|---|")
rows = []
for cond, g in trials.groupby("condition"):
    L = lab[lab.condition == cond]
    labelled = set(L.query_id)
    unlabelled = g[~g.query_id.isin(labelled)].judge_correct
    j = g.judge_correct.mean()
    h = L.human_correct.mean()
    rect = L.judge_correct - L.human_correct
    ppi = unlabelled.mean() - rect.mean()
    se_ppi = np.sqrt(unlabelled.var(ddof=1) / len(unlabelled) + rect.var(ddof=1) / len(L))
    rg = float(np.clip((j + spec - 1) / (sens + spec - 1), 0, 1))
    rows.append((j, f"| {cond} | {interval(j, np.sqrt(j * (1 - j) / len(g)))} (n={len(g)}) | "
                    f"{interval(h, np.sqrt(h * (1 - h) / len(L)))} (n={len(L)}) | {interval(ppi, se_ppi)} | {rg:.3f} |"))
for _, line in sorted(rows, reverse=True):
    print(line)
