"""Summarize the pilot probe outputs in ./out/ into summary.md and summary.json."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"
RETRIEVERS = ["bm25", "minilm-l6", "bge-small", "bge-base"]
CONDITIONS = ["no_context", "oracle", "bm25", "minilm-l6", "bge-small", "bge-base"]
rng = np.random.default_rng(0)
B = 2000


def boot_ci(x):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def icc1(mat):
    """One-way random-effects ICC(1): rows = queries, cols = conditions."""
    n, k = mat.shape
    grand = mat.mean()
    msb = k * ((mat.mean(1) - grand) ** 2).sum() / (n - 1)
    msw = ((mat - mat.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))


def load(path):
    return [json.loads(l) for l in path.open(encoding="utf-8")] if path.exists() else []


summary, md = {}, ["# Pilot probe summary", ""]
timings = json.loads((OUT / "timings.json").read_text()) if (OUT / "timings.json").exists() else {}

for name in ["repliqa4", "mirage"]:
    s = summary[name] = {}
    md += [f"## {name}", "", "### Retrieval (1,000 sampled queries, exact search, 95% query-bootstrap CIs)", "",
           "| Retriever | Hit@5 | MRR@10 | NDCG@10 | corpus embed |", "|---|---|---|---|---|"]
    ranks = {r: {x["qid"]: x for x in load(OUT / f"ranks_{name}_{r}.jsonl")} for r in RETRIEVERS}
    ranks = {r: v for r, v in ranks.items() if v}
    for r, v in ranks.items():
        rows = list(v.values())
        s[r] = {m: boot_ci([x[m] for x in rows]) for m in ["hit@5", "mrr@10", "ndcg@10"]}
        t = timings.get(f"{name}/{r}", {})
        tt = f"{t['embed_corpus_s'] / 60:.1f} min ({t['chunks_per_s']}/s)" if "embed_corpus_s" in t else "n/a"
        md.append(f"| {r} | {fmt(s[r]['hit@5'])} | {fmt(s[r]['mrr@10'])} | {fmt(s[r]['ndcg@10'])} | {tt} |")
    common = set.intersection(*(set(v) for v in ranks.values())) if ranks else set()
    if len(ranks) > 1 and common:
        nd = np.array([[ranks[r][q]["ndcg@10"] for r in ranks] for q in sorted(common)])
        hit = np.array([[ranks[r][q]["hit@5"] for r in ranks] for q in sorted(common)])
        s["within_query_sd_ndcg"] = float(nd.std(1, ddof=1).mean())
        s["share_all_retrievers_tie_hit5"] = float((hit.min(1) == hit.max(1)).mean())
        s["share_all_hit5"] = float((hit.min(1) == 1).mean())
        md += ["", f"- Within-query SD of NDCG@10 across {len(ranks)} retrievers (mean over queries): "
                   f"{s['within_query_sd_ndcg']:.3f}",
               f"- Queries where every retriever agrees on Hit@5: {s['share_all_retrievers_tie_hit5']:.1%} "
               f"(all hit: {s['share_all_hit5']:.1%})"]

    gen = [g for g in load(OUT / f"gen_{name}.jsonl")]
    if not gen:
        md.append("")
        continue
    rep0 = [g for g in gen if g["rep"] == 0]
    by = {}
    for g in rep0:
        by.setdefault(g["condition"], {})[g["qid"]] = g
    md += ["", "### Generation (50 queries, stand-in generator qwen3.5:9b, reference-based cheap metrics)", "",
           "| Condition | containment | token recall |", "|---|---|---|"]
    for c in CONDITIONS:
        if c in by:
            rows = list(by[c].values())
            s[f"gen_{c}"] = {m: boot_ci([x[m] for x in rows]) for m in ["containment", "token_recall"]}
            md.append(f"| {c} | {fmt(s[f'gen_{c}']['containment'])} | {fmt(s[f'gen_{c}']['token_recall'])} |")
    if "oracle" in by and "no_context" in by:
        qs = sorted(set(by["oracle"]) & set(by["no_context"]))
        for m in ["containment", "token_recall"]:
            d = [by["oracle"][q][m] - by["no_context"][q][m] for q in qs]
            s[f"headroom_{m}"] = boot_ci(d)
            md.append(f"- Headroom (Oracle − No-Context), {m}: {fmt(s[f'headroom_{m}'])}")
            nc, orc = np.mean([by["no_context"][q][m] for q in qs]), np.mean([by["oracle"][q][m] for q in qs])
            for c in ["bm25", "minilm-l6", "bge-small", "bge-base"]:
                if c in by and orc > nc:
                    share = (np.mean([by[c][q][m] for q in qs if q in by[c]]) - nc) / (orc - nc)
                    s[f"headroom_share_{c}_{m}"] = float(share)
                    md.append(f"  - headroom share {c}: {share:.2f}")
        conds = [c for c in CONDITIONS if c in by]
        qs = sorted(set.intersection(*(set(by[c]) for c in conds)))
        mat = np.array([[by[c][q]["token_recall"] for c in conds] for q in qs])
        s["icc1_token_recall"] = icc1(mat)
        md.append(f"- ICC(1) of token recall by query across {len(conds)} conditions: {s['icc1_token_recall']:.2f}")
        for a, b in [("minilm-l6", "bge-base"), ("minilm-l6", "bge-small"), ("bm25", "minilm-l6")]:
            if a in by and b in by:
                d = [by[b][q]["token_recall"] - by[a][q]["token_recall"] for q in qs]
                s[f"paired_sd_{a}_vs_{b}"] = float(np.std(d, ddof=1))
                md.append(f"- SD of paired token-recall differences {b} − {a}: {s[f'paired_sd_{a}_vs_{b}']:.3f}")
    rep1 = {(g["qid"], g["condition"]): g for g in gen if g["rep"] == 1}
    pairs = [(by[c][q]["answer"], g["answer"]) for (q, c), g in rep1.items() if c in by and q in by[c]]
    if pairs:
        s["identical_rerun_rate"] = float(np.mean([a == b for a, b in pairs]))
        md.append(f"- Identical output on rerun (temperature 0, seed 42): {s['identical_rerun_rate']:.1%} of {len(pairs)}")
    warm = [g for g in gen if g.get("prompt_ns") and g.get("gen_ns") and g["prompt_ns"] > 0][5:]
    if warm:
        pt = sum(g["prompt_tokens"] for g in warm) / (sum(g["prompt_ns"] for g in warm) / 1e9)
        gt = sum(g["gen_tokens"] for g in warm) / (sum(g["gen_ns"] for g in warm) / 1e9)
        s["prompt_tok_s"], s["gen_tok_s"] = pt, gt
        s["mean_prompt_tokens"] = float(np.mean([g["prompt_tokens"] for g in warm if g["condition"] != "no_context"]))
        s["mean_wall_s"] = float(np.mean([g["wall_s"] for g in warm]))
        md.append(f"- Throughput: prompt {pt:.0f} tok/s, generation {gt:.0f} tok/s; mean wall {s['mean_wall_s']:.1f} s/call; "
                  f"mean context prompt {s['mean_prompt_tokens']:.0f} tokens")
    md.append("")

# Workload extrapolation with measured throughput (from whichever dataset has it)
tp = [summary[n] for n in summary if "prompt_tok_s" in summary[n]]
if tp:
    pt = np.mean([t["prompt_tok_s"] for t in tp])
    gt = np.mean([t["gen_tok_s"] for t in tp])
    gen_h = 6500 * (1500 / pt + 100 / gt) / 3600
    judge_h = 20000 * (2000 / pt + 200 / gt) / 3600
    summary["extrapolation_hours"] = {"generation": gen_h, "judge_20k_calls": judge_h}
    md += ["## Workload extrapolation (measured throughput, same-size judge)", "",
           f"- 6.5k generations (1.5k in / 100 out): {gen_h:.1f} h",
           f"- 20k judge calls (2k in / 200 out): {judge_h:.1f} h", ""]
q06 = [v for k, v in timings.items() if k.endswith("qwen3-0.6b") and "chunks_per_s" in v]
if q06:
    cps = np.mean([v["chunks_per_s"] for v in q06])
    summary["qwen3_4b_estimate_chunks_per_s"] = cps * 0.6 / 4.0
    md += [f"- Qwen3-Embedding-4B estimate (0.6B speed × 0.6/4 params): ~{cps * 0.6 / 4:.1f} chunks/s on this CPU, "
           f"i.e. ~{36864 / (cps * 0.6 / 4) / 3600:.1f} h for a 37k-chunk corpus", ""]

(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
(OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
