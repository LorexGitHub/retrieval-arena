"""Hybrid retrieval, descriptive only: BM25 fused with each embedding model by reciprocal rank fusion
(Cormack et al., SIGIR 2009). Works from the stored rankings (config.TOP_N per condition), so nothing
is embedded or generated again. Hybrid retrieval stays outside the scope of the main question
(thesis 1.3); this table reports only how often the fused ranking finds a gold chunk.
"""
from __future__ import annotations

import pandas as pd

from . import config, datasets, metrics, retrieve

RRF_K = 60  # the constant of Cormack et al. 2009


def rrf(rankings: list[list[str]], k: int = RRF_K, top_n: int = config.TOP_N) -> list[str]:
    """Fused ranking: score(c) = sum over rankings of 1 / (k + rank). Ties go to the lower chunk id,
    as in the dense and BM25 paths. A chunk outside a stored list adds nothing for that list."""
    score: dict[str, float] = {}
    for ranked in rankings:
        for i, c in enumerate(ranked):
            score[c] = score.get(c, 0.0) + 1.0 / (k + i + 1)
    return sorted(score, key=lambda c: (-score[c], c))[:top_n]


def hit_rates(ranked_by_qid: dict[str, list[str]], queries: list[dict]) -> dict[str, float]:
    out = {}
    for k in config.CUTOFFS:
        hits = [metrics.retrieval_metrics(ranked_by_qid[q["qid"]], q["gold"], k)[f"hit@{k}"] for q in queries]
        out[f"hit@{k}"] = sum(hits) / len(hits)
    return out


def table(ds: datasets.Dataset, runs: dict[str, dict[str, dict]] | None = None) -> pd.DataFrame:
    """One row per embedding model: Hit@1/3/5/10 of BM25, the model alone and the fused ranking."""
    runs = runs if runs is not None else retrieve.load_runs(ds.name)
    qids = [q["qid"] for q in ds.queries]
    bm25 = {qid: runs[config.BM25_KEY][qid]["ids"] for qid in qids}
    bm25_hits = hit_rates(bm25, ds.queries)
    rows = []
    for cond in sorted(runs):
        if config.condition_kind(cond) != "embedding":
            continue
        dense = {qid: runs[cond][qid]["ids"] for qid in qids}
        fused = {qid: rrf([bm25[qid], dense[qid]]) for qid in qids}
        row = {"dataset": ds.name, "model": cond, "queries": len(qids)}
        for name, hits in (("bm25", bm25_hits), ("dense", hit_rates(dense, ds.queries)),
                           ("hybrid", hit_rates(fused, ds.queries))):
            row.update({f"{name}_{m}": v for m, v in hits.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    for k in config.CUTOFFS:
        df[f"gain@{k}"] = df[f"hybrid_hit@{k}"] - df[[f"bm25_hit@{k}", f"dense_hit@{k}"]].max(axis=1)
    return df
