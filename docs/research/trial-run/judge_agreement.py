"""How well do the judge and the cheap answer metrics agree with the human labels in annotation.csv?

    python docs/research/trial-run/judge_agreement.py data/trial-run repliqa > docs/research/trial-run/judge-agreement.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from arena.annotate import cohen_kappa  # noqa: E402

data_dir = Path(sys.argv[1])
dataset = sys.argv[2] if len(sys.argv) > 2 else "repliqa"
d = data_dir / dataset
N_BOOT, SEED = 5000, 0

sheet = pd.read_csv(d / "annotation.csv")
key = pd.read_csv(d / "annotation_key.csv").drop(columns=["judge_correct"])
latest = {}
for line in (d / "judgments.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    latest[(r["qid"], r["condition"])] = r.get("correct")
trials = pd.read_parquet(d / "trials.parquet")
cols = ["exact_match", "containment", "token_recall", "rouge_l", "semantic_similarity"]
m = (sheet.merge(key, on=["item", "set"])
     .merge(trials[["query_id", "condition", *cols]], on=["query_id", "condition"], how="left"))
m["judge"] = [float(latest[(q, c)]) for q, c in zip(m.query_id, m.condition)]
m = m[m.human_correct.notna()].copy()
m["human"] = m.human_correct.astype(int)


def boot_ci(stat, n: int) -> list[float]:
    rng = np.random.default_rng(SEED)
    vals = [stat(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return [round(float(v), 3) for v in np.nanpercentile(vals, [2.5, 97.5])]


def auc(score: np.ndarray, human: np.ndarray) -> float:
    pos, neg = score[human == 1], score[human == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


print(f"# Judge and answer metrics against human labels: {data_dir.name}/{dataset}\n")
print(f"{len(m)} labelled trials ({(m.set == 'dev').sum()} dev, {(m.set == 'val').sum()} val), "
      f"one trial per query per set, stratified across {m.condition.nunique()} conditions. "
      f"Humans marked {m.human.mean():.1%} correct; the judge {m.judge.mean():.1%}.\n")

for s in ("val", "dev", "all"):
    x = m if s == "all" else m[m.set == s]
    h, j = x.human.to_numpy(), x.judge.astype(int).to_numpy()
    tp, tn = int(((h == 1) & (j == 1)).sum()), int(((h == 0) & (j == 0)).sum())
    fp, fn = int(((h == 0) & (j == 1)).sum()), int(((h == 1) & (j == 0)).sum())
    k = cohen_kappa(h, j)
    print(f"## Judge vs human: {s} (n = {len(x)})\n")
    print(f"- Cohen's kappa {k:.3f} {fmt_ci(boot_ci(lambda r: cohen_kappa(h[r], j[r]), len(x)))}")
    print(f"- Percent agreement {np.mean(h == j):.3f}")
    print(f"- Phi (Pearson r of the two 0/1 labels) {np.corrcoef(h, j)[0, 1]:.3f}")
    print(f"- Judge sensitivity (finds human-correct answers) {tp / max(1, tp + fn):.3f}; "
          f"specificity (rejects human-incorrect answers) {tn / max(1, tn + fp):.3f}\n")
    print("| | judge correct | judge incorrect |\n|---|---|---|")
    print(f"| human correct | {tp} | {fn} |\n| human incorrect | {fp} | {tn} |\n")

print("## Every automatic score against the human labels (all 150)\n")
print("AUC is threshold-free: the chance that a human-correct answer scores higher than a human-incorrect one "
      "(0.5 = no signal, 1 = perfect). Kappa is only defined for the scores that are already 0/1.\n")
print("| score | AUC [95% CI] | Cohen's kappa [95% CI] |\n|---|---|---|")
h = m.human.to_numpy()
for name in ["judge", *cols]:
    sc = m[name].astype(float).to_numpy()
    ok = ~np.isnan(sc)
    a = auc(sc[ok], h[ok])
    a_ci = boot_ci(lambda r: auc(sc[ok][r], h[ok][r]), int(ok.sum()))
    binary = set(np.unique(sc[ok])) <= {0.0, 1.0}
    if binary:
        k = cohen_kappa(h[ok], sc[ok].astype(int))
        k_cell = f"{k:.3f} {fmt_ci(boot_ci(lambda r: cohen_kappa(h[ok][r], sc[ok][r].astype(int)), int(ok.sum())))}"
    else:
        k_cell = "(continuous)"
    print(f"| {name} | {a:.3f} {fmt_ci(a_ci)} | {k_cell} |")
print()

print("## Continuous scores turned into a verdict\n")
print("A continuous score needs a cut-off before it can say correct or incorrect. The fair test picks the cut-off "
      "that maximises kappa on dev and applies it to val. The optimistic one picks it on val itself.\n")
dev, val = m[m.set == "dev"], m[m.set == "val"]
print("| score | cut-off from dev | val kappa | best cut-off on val | val kappa (optimistic) |\n|---|---|---|---|---|")
print(f"| judge | none needed | {cohen_kappa(val.human, val.judge.astype(int)):.3f} | none needed | "
      f"{cohen_kappa(val.human, val.judge.astype(int)):.3f} |")
for name in ("token_recall", "rouge_l", "semantic_similarity"):
    def kap(x, th):
        return cohen_kappa(x.human, (x[name] >= th).astype(int))
    th_dev = max(np.unique(dev[name].round(3)), key=lambda th: (kap(dev, th), -abs(th - 0.5)))
    th_val = max(np.unique(val[name].round(3)), key=lambda th: kap(val, th))
    print(f"| {name} | {th_dev:.3f} | {kap(val, th_dev):.3f} | {th_val:.3f} | {kap(val, th_val):.3f} |")
print()

print("## Per condition: share correct by human vs judge (all 150)\n")
g = m.groupby("condition").agg(n=("human", "size"), human=("human", "mean"), judge=("judge", "mean"),
                               agreement=("human", lambda s: float((s == m.loc[s.index, "judge"]).mean())))
print("| condition | n | human correct | judge correct | agreement |\n|---|---|---|---|---|")
for c, r in g.sort_values("human", ascending=False).iterrows():
    print(f"| {c} | {int(r.n)} | {r.human:.3f} | {r.judge:.3f} | {r.agreement:.3f} |")
rho = spearmanr(g.human, g.judge).statistic
print(f"\nSpearman rank correlation of the per-condition shares: {rho:.3f} (n = {len(g)} conditions).\n")

print("## Every disagreement\n")
print("| item | set | condition | question | reference | answer | human | judge |\n|---|---|---|---|---|---|---|---|")


def short(t: str, n: int = 120) -> str:
    t = " ".join(str(t).split()).replace("|", "/")
    return t if len(t) <= n else t[: n - 3] + "..."


for r in m[m.human != m.judge].sort_values(["set", "item"]).itertuples():
    print(f"| {r.item} | {r.set} | {r.condition} | {short(r.question, 90)} | {short(r.reference)} | {short(r.answer)} | "
          f"{'correct' if r.human else 'incorrect'} | {'correct' if r.judge else 'incorrect'} |")
