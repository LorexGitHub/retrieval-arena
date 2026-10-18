"""Stage `geometry`: compare the embedding spaces of every pair of embedding models (spec amendments §6.1).

Per pair: linear CKA on one seeded sample of cached corpus vectors, the mean top-k Jaccard overlap
of the rankings, and per generator the share of queries with the same panel verdict. Spearman's rho
between CKA and verdict agreement per generator is descriptive only. Pairs are listed in one model
order from average-linkage clustering on 1 - CKA, which the notebook's heatmaps share.

Writes data/v2/<dataset>/geometry.json
"""
from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from . import config, stats
from .datasets import Dataset
from .retrieve import load_runs, vector_cache


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Kornblith et al. (ICML 2019) in feature space, so the widths of X and Y may differ."""
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def topk_jaccard(a: dict[str, list[str]], b: dict[str, list[str]], k: int = config.K) -> float:
    """Mean over the queries both rank of |A ∩ B| / |A ∪ B| for the top-k id sets."""
    qids = a.keys() & b.keys()
    return float(np.mean([len(set(a[q][:k]) & set(b[q][:k])) / len(set(a[q][:k]) | set(b[q][:k]))
                          for q in qids])) if qids else math.nan


def verdict_agreement(a: pd.Series, b: pd.Series) -> float:
    """Share of queries with the same verdict among the queries where both have one."""
    both = pd.concat([a, b], axis=1, join="inner").dropna()
    return float((both.iloc[:, 0] == both.iloc[:, 1]).mean()) if len(both) else math.nan


def cluster_order(cka: pd.DataFrame) -> list[str]:
    dist = squareform(np.clip(1 - cka.to_numpy(), 0, None), checks=False)
    tree = hierarchy.optimal_leaf_ordering(hierarchy.linkage(dist, "average"), dist)
    return [cka.index[i] for i in hierarchy.leaves_list(tree)]


def _vectors(ds: Dataset, models: list[str]) -> dict[str, np.ndarray]:
    runs_dir = config.dataset_dir(ds.name) / "runs"
    n = len(ds.chunks)
    idx = np.sort(np.random.default_rng(config.ANALYSIS_SEED).choice(n, min(config.CKA_CHUNKS, n), replace=False))
    out = {}
    for key in models:
        meta = json.loads((runs_dir / f"{key}.meta.json").read_text())
        if meta["corpus_hash"] != ds.corpus_hash():
            raise ValueError(f"run {key} was retrieved on another corpus; rerun "
                             f"`python -m arena retrieve --dataset {ds.name} --models {key} --skip-bm25`")
        path = vector_cache(ds.name, key, meta["spec"], meta["corpus_hash"])
        if not path.exists():
            raise FileNotFoundError(f"corpus vectors of {key} missing at {path}; run "
                                    f"`python -m arena retrieve --dataset {ds.name} --models {key} --skip-bm25`")
        out[key] = np.load(path, mmap_mode="r")[idx]
    return out


def _num(x: float) -> float | None:
    """JSON has no NaN."""
    return None if math.isnan(x) else round(float(x), 6)


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return _num(sps.spearmanr(x, y).statistic)


def run(ds: Dataset, log=print) -> Path:
    d = config.dataset_dir(ds.name)
    runs = load_runs(ds.name)
    models = sorted(k for k in runs if config.condition_kind(k) == "embedding")
    if len(models) < 2:
        raise ValueError(f"geometry compares pairs of embedding models; {ds.name} has runs for {models}")
    vectors = _vectors(ds, models)
    cka = pd.DataFrame(1.0, index=models, columns=models)
    for a, b in combinations(models, 2):
        cka.loc[a, b] = cka.loc[b, a] = linear_cka(vectors[a], vectors[b])
    order = cluster_order(cka)

    verdicts = {}
    if (d / "trials.parquet").exists():
        df = pd.read_parquet(d / "trials.parquet")
        verdicts = {g: stats.wide(t, stats.PRIMARY, models) for g, t in df.groupby("generator")}
    else:
        log("no trials.parquet yet: CKA and top-k overlap only, no verdict agreement")

    pairs = []
    for i, j in combinations(range(len(order)), 2):
        a, b = order[i], order[j]
        ids_a = {q: r["ids"] for q, r in runs[a].items()}
        ids_b = {q: r["ids"] for q, r in runs[b].items()}
        pairs.append({"a": a, "b": b, "cka": _num(cka.loc[a, b]), "jaccard": _num(topk_jaccard(ids_a, ids_b)),
                      "agreement": {g: _num(verdict_agreement(w[a], w[b])) for g, w in verdicts.items()
                                    if a in w and b in w}})
    spearman = {}
    for g in verdicts:
        have = [p for p in pairs if p["agreement"].get(g) is not None]
        spearman[g] = _spearman([p["cka"] for p in have], [p["agreement"][g] for p in have])

    out = d / "geometry.json"
    out.write_text(json.dumps({"dataset": ds.name, "chunks": len(next(iter(vectors.values()))),
                               "seed": config.ANALYSIS_SEED, "k": config.K, "order": order, "pairs": pairs,
                               "spearman": spearman,
                               "spearman_note": "descriptive: the pairs share models, so they are not independent"},
                              indent=1))
    return out
