"""Show how one run graded each condition: per-condition means, a few queries traced through every
condition (retrieval rank, answer, token metrics, judge verdict), and the trials where the judge and
the token metrics disagree.

    python docs/research/trial-run/walkthrough.py data/trial-run repliqa 4 > docs/research/trial-run/walkthrough.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

data_dir = Path(sys.argv[1])
dataset = sys.argv[2] if len(sys.argv) > 2 else "repliqa"
n_queries = int(sys.argv[3]) if len(sys.argv) > 3 else 4
d = data_dir / dataset

df = pd.read_parquet(d / "trials.parquet")
queries = {q["qid"]: q for q in map(json.loads, (d / "queries.jsonl").read_text(encoding="utf-8").splitlines())}
order = ["no_context", "oracle", "bm25"] + sorted(c for c in df.condition.unique() if c not in ("no_context", "oracle", "bm25"))
order = [c for c in order if c in set(df.condition)]


def short(text: str, n: int = 140) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= n else text[: n - 3] + "..."


def verdict(x) -> str:
    return "n/a" if pd.isna(x) else ("correct" if x else "incorrect")


def md_table(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join([frame.index.name or ""] + list(frame.columns)) + " |"
    rule = "|" + "---|" * (len(frame.columns) + 1)
    rows = ["| " + " | ".join([str(i)] + [f"{v:.3f}" for v in row]) + " |" for i, row in zip(frame.index, frame.to_numpy())]
    return "\n".join([head, rule, *rows])


print(f"# Walkthrough: {data_dir.name}/{dataset}\n")
print(f"{len(df)} trials, {df.query_id.nunique()} queries, {df.condition.nunique()} conditions. "
      f"Judge status: {df.judge_status.value_counts().to_dict()}.\n")

print("## Mean per condition\n")
cols = ["hit@5", "mrr@5", "ndcg@5", "judge_correct", "token_recall", "containment", "abstained"]
means = df.groupby("condition")[cols].mean().reindex(order).round(3)
print(md_table(means), "\n")

print("## Queries traced through every condition\n")
print("Chosen deterministically: queries where the retrievers disagree most on the judge verdict, then by query id.\n")
spread = (df[df.kind != "anchor"].groupby("query_id").judge_correct.agg(lambda s: s.mean() * (1 - s.mean()))
          .sort_values(ascending=False, kind="stable"))
for qid in spread.index[:n_queries]:
    q = queries[qid]
    print(f"### `{qid}`\n")
    print(f"- Question: {short(q['query'], 300)}")
    print(f"- Reference answer: {short(' / '.join(q['answers']), 300)}")
    print(f"- Gold chunks: {', '.join(q['gold'])}\n")
    print("| condition | hit@5 | first gold rank | answer | token recall | judge |")
    print("|---|---|---|---|---|---|")
    for c in order:
        r = df[(df.query_id == qid) & (df.condition == c)]
        if r.empty:
            continue
        r = r.iloc[0]
        hit = "" if pd.isna(r.get("hit@5")) else int(r["hit@5"])
        rank = "" if pd.isna(r.get("first_gold_rank")) else int(r["first_gold_rank"])
        print(f"| {c} | {hit} | {rank} | {short(r.answer)} | {r.token_recall:.2f} | {verdict(r.judge_correct)} |")
    print()

print("## Judge versus token metrics\n")
ok = df[df.judge_status == "ok"]
lenient = ok[(ok.judge_correct == 1) & (ok.token_recall < 0.3)]
strict = ok[(ok.judge_correct == 0) & (ok.containment == 1)]
print(f"- Judge says correct but token recall < 0.3: {len(lenient)} of {len(ok)} judged trials.")
print(f"- Judge says incorrect but the answer contains a reference answer verbatim: {len(strict)}.\n")
for title, part in (("Correct by the judge, low token recall", lenient), ("Incorrect by the judge, reference contained", strict)):
    if part.empty:
        continue
    print(f"### {title} (up to 8)\n")
    print("| query | condition | answer | reference | token recall |")
    print("|---|---|---|---|---|")
    for r in part.sort_values(["query_id", "condition"]).head(8).itertuples():
        refs = " / ".join(queries[r.query_id]["answers"])
        print(f"| `{r.query_id}` | {r.condition} | {short(r.answer, 110)} | {short(refs, 110)} | {r.token_recall:.2f} |")
    print()
