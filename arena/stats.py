"""Analysis plan (evaluation-design.md §5, frozen by spec §9) over trials.parquet.

Ground rules implemented here:
- the query is the resampling unit (cluster bootstrap over queries; Field & Welsh, JRSS B 2007);
- Oracle and No-Context enter only the headroom analysis; correlations use the 11 retriever
  conditions (embedding models + BM25);
- a sensitivity condition (config.SENSITIVITY) enters no analysis but `sensitivity`;
- every pre-registered analysis stays on block 0; block 1 adds models only (spec amendments §4.4);
- every analysis runs per dataset, per outcome and per generator (spec amendments §0);
- the main question (risk difference, bridge, metric comparison) uses the 1,250 confirmation queries
  unless all 1,400 are asked for; the model comparison uses all 1,400 (spec amendments §7.1).

The pre-registered estimates are review board recommendation 5, worded in the analysis plan of
review-2026-10-11/r4/methodologist.md §3; `pre_registered` computes them all. Intervals are
bootstrap percentile intervals (the plan names BCa as standard with percentile as control;
percentile is used throughout here for the clustered case).
"""
from __future__ import annotations

import logging
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import config

PRIMARY = "judge_correct"
SESOI = 0.05
AUC_MARGIN = 0.02      # a metric is "equivalent" to Hit@5 if its AUC difference lies within ±0.02
FREEDMAN_SE = 4        # the share explained is reported only for total effects of at least 4 SE
METRICS = ("hit@5", "mrr@5", "ndcg@5", "recall@5", "hit@10")
RETRIEVER_KINDS = ("embedding", "bm25")
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- helpers

def _check_one_generator(df: pd.DataFrame) -> None:
    """An analysis covers one generator's trials, where a (query, condition) pair occurs once."""
    doubled = df.duplicated(["query_id", "condition"])
    if doubled.any():
        raise ValueError(f"{int(doubled.sum())} (query, condition) pairs occur twice; "
                         f"pass the trials of one generator (spec amendments §0)")


def wide(df: pd.DataFrame, col: str, conditions: list[str] | None = None) -> pd.DataFrame:
    _check_one_generator(df)
    w = df.pivot_table(index="query_id", columns="condition", values=col, aggfunc="first")
    if conditions is not None:
        w = w[[c for c in conditions if c in w.columns]]
    return w


def complete(w: pd.DataFrame) -> pd.DataFrame:
    """Queries with a value under every condition (paired analyses need complete rows)."""
    out = w.dropna(axis=0, how="any")
    if len(out) < len(w):
        logger.warning("dropped %d of %d queries with an incomplete trial", len(w) - len(out), len(w))
    return out


def _retriever_trials(df: pd.DataFrame, kinds: tuple[str, ...] = RETRIEVER_KINDS) -> pd.Series:
    """Trials of block 0's retriever conditions, the only ones a pre-registered analysis sees (§4.4)."""
    return df.kind.isin(kinds) & (df.block == 0)


def retriever_conditions(df: pd.DataFrame) -> list[str]:
    return sorted(df.loc[_retriever_trials(df), "condition"].unique())


def embedding_conditions(df: pd.DataFrame) -> list[str]:
    return sorted(df.loc[_retriever_trials(df, ("embedding",)), "condition"].unique())


def _query_set(df: pd.DataFrame, query_set: str) -> pd.DataFrame:
    """"confirmation" keeps the queries outside the exploration set; "all" keeps every query."""
    if query_set == "all":
        return df
    if query_set != "confirmation":
        raise ValueError(f"query_set is 'confirmation' or 'all', not {query_set!r}")
    if "exploration" not in df:
        raise ValueError("the trials carry no exploration flag; score them again (spec amendments §7.1)")
    return df[~df.exploration.astype(bool)]


def _paired(df: pd.DataFrame, cols: list[str], conditions: list[str]) -> tuple[list[np.ndarray], pd.Index, list[str]]:
    """One query × condition matrix per column, over the queries complete in every column."""
    ws = [wide(df, c, conditions) for c in cols]
    idx = complete(pd.concat(ws, axis=1, keys=range(len(ws)))).index
    return [w.loc[idx].to_numpy(float) for w in ws], idx, list(ws[0].columns)


def boot_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _weights(units: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Cluster-bootstrap counts, n_boot × len(units): each query counts as often as its unit, the
    query itself or its document, is drawn."""
    codes, uniq = pd.factorize(np.asarray(units))
    draws = np.random.default_rng(seed).multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot)
    return draws[:, codes].astype(float)


def _units(df: pd.DataFrame, idx: pd.Index, cluster: str) -> np.ndarray:
    if cluster == "query":
        return idx.to_numpy()
    if cluster != "document":
        raise ValueError(f"cluster is 'query' or 'document', not {cluster!r}")
    if "document_id" not in df or df.document_id.isna().any():
        raise ValueError("a document bootstrap needs a document_id on every trial")
    return df.groupby("query_id").document_id.first().reindex(idx).to_numpy()


def _fe_ols(Z: np.ndarray, y: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS with query fixed effects: Z (queries × conditions × regressors) and y (queries ×
    conditions) are demeaned within each query. Returns the coefficients on all queries and on
    every resample of W, built from per-query cross-products."""
    XX = np.einsum("qkp,qkr->qpr", Z, Z)
    Xy = np.einsum("qkp,qk->qp", Z, y)
    point = np.linalg.solve(XX.sum(0), Xy.sum(0))
    boots = np.linalg.solve(np.einsum("bq,qpr->bpr", W, XX), np.einsum("bq,qp->bp", W, Xy)[..., None])[..., 0]
    return point, boots


def ci(values: np.ndarray, level: float = 0.95) -> list[float]:
    a = (1 - level) / 2
    lo, hi = np.nanpercentile(values, [100 * a, 100 * (1 - a)])
    return [float(lo), float(hi)]


def holm(pvals: list[float]) -> list[float]:
    """Holm (1979) step-down adjusted p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def icc1(Y: np.ndarray) -> float:
    """ICC(1) from a one-way random-effects ANOVA; rows = queries, columns = conditions."""
    n, k = Y.shape
    grand = Y.mean()
    msb = k * ((Y.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msw = ((Y - Y.mean(axis=1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw)) if (msb + (k - 1) * msw) > 0 else float("nan")


# --------------------------------------------------------------------------- descriptives

def condition_table(df: pd.DataFrame, cols: list[str], n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Mean and query-bootstrap 95% CI per condition for each column."""
    rows = []
    for col in cols:
        w = wide(df, col)
        for c in w.columns:
            v = w[c].dropna().to_numpy()
            if len(v) == 0:
                continue
            idx = boot_indices(len(v), n_boot, seed)
            rows.append({"condition": c, "metric": col, "n": len(v), "mean": v.mean(), "ci95": ci(v[idx].mean(axis=1))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- TF1: headroom

def headroom(df: pd.DataFrame, outcome: str = PRIMARY, n_boot: int = 5000, seed: int = 0) -> dict:
    """Headroom share H_c = (Q_c - Q_none) / (Q_oracle - Q_none), ratio of means over the same
    queries; spread S = H_best - H_worst over embedding models, best/worst re-chosen in every
    resample (against the winner's curse)."""
    conds = ["no_context", "oracle"] + retriever_conditions(df)
    Y = complete(wide(df, outcome, conds))
    emb = [c for c in embedding_conditions(df) if c in Y.columns]
    M = Y.to_numpy(float)
    col = {c: i for i, c in enumerate(Y.columns)}

    def shares(rows):
        m = M[rows].mean(axis=0)
        hr = m[col["oracle"]] - m[col["no_context"]]
        h = {c: (m[col[c]] - m[col["no_context"]]) / hr if hr != 0 else np.nan for c in Y.columns}
        e = np.array([h[c] for c in emb])
        return hr, h, np.nanmax(e) - np.nanmin(e), 1 - np.nanmax(e)

    hr, h, spread, gap = shares(np.arange(len(M)))
    B = boot_indices(len(M), n_boot, seed)
    bh: dict[str, list[float]] = {c: [] for c in Y.columns}
    bhr: list[float] = []
    bs: list[float] = []
    bg: list[float] = []
    for rows in B:
        a, b, s, g = shares(rows)
        bhr.append(a)
        bs.append(s)
        bg.append(g)
        for c in Y.columns:
            bh[c].append(b[c])
    best = max(emb, key=lambda c: h[c])
    worst = min(emb, key=lambda c: h[c])
    return {
        "n_queries": len(M), "outcome": outcome,
        "mean": {c: float(M[:, col[c]].mean()) for c in Y.columns},
        "headroom": float(hr), "headroom_ci95": ci(np.array(bhr)),
        "share": {c: float(h[c]) for c in Y.columns if c not in ("oracle", "no_context")},
        "share_ci95": {c: ci(np.array(bh[c])) for c in Y.columns if c not in ("oracle", "no_context")},
        "spread_S": float(spread), "spread_ci95": ci(np.array(bs)), "best": best, "worst": worst,
        "residual_gap": float(gap), "residual_gap_ci95": ci(np.array(bg)),
        "bm25_share": float(h["bm25"]) if "bm25" in h else None,
    }


# --------------------------------------------------------------------------- TF1: model comparison

def minimum_detectable_difference(sd: float, n: int, m: int = 9, alpha: float = 0.05, power: float = 0.8) -> float:
    """The smallest paired mean difference that a two-sided test at alpha/m, the first step of Holm
    over m contrasts, detects with the given power (normal approximation; review board
    r1/experiment-auditor.md: about 0.070 at SD 0.51 and n = 700)."""
    return float((sps.norm.ppf(1 - alpha / (2 * m)) + sps.norm.ppf(power)) * sd / np.sqrt(n))


def _sign_flip_p(D: np.ndarray, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """Two-sided sign-flip randomization p-value of the mean of each column of paired differences."""
    obs = np.abs(D.mean(axis=0))
    hits = np.zeros(D.shape[1])
    for s in range(0, n_perm, 1000):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(min(1000, n_perm - s), len(D)))
        hits += (np.abs(signs @ D / len(D)) >= obs - 1e-12).sum(axis=0)
    return (hits + 1) / (n_perm + 1)


def vs_best(df: pd.DataFrame, outcome: str = PRIMARY, sesoi: float = SESOI, query_set: str = "all",
            n_perm: int = 10000, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """TF1's confirmatory family: each block-0 embedding model against the one with the highest
    observed correctness on the same queries, as in practice (r3/methodologist.md F3), on every
    query unless `query_set="confirmation"`. Per contrast the paired mean difference, a sign-flip
    randomization p-value, query-bootstrap CIs (95 % and 90 %), the minimum detectable difference
    at its SD, and Holm over the family. Verdict: worse (Holm p < 0.05) / equivalent (90 % CI
    inside ±SESOI) / inconclusive."""
    _check_one_generator(df)
    df = _query_set(df, query_set)
    Y = complete(wide(df, outcome, embedding_conditions(df)))
    best = Y.mean().idxmax()
    others = [c for c in Y.columns if c != best]
    D = Y[others].to_numpy(float) - Y[[best]].to_numpy(float)
    p = _sign_flip_p(D, n_perm, np.random.default_rng(seed))
    bm = _weights(Y.index.to_numpy(), n_boot, seed) @ D / len(D)
    out = pd.DataFrame({"model": others, "reference": best, "n": len(D), "mean_diff": D.mean(axis=0),
                        "sd_diff": D.std(axis=0, ddof=1), "p": p,
                        "ci95": [ci(bm[:, j], 0.95) for j in range(len(others))],
                        "ci90": [ci(bm[:, j], 0.90) for j in range(len(others))]})
    out["mdd"] = [minimum_detectable_difference(s, len(D), len(others)) for s in out.sd_diff]
    out["p_holm"] = holm(out.p.tolist())

    def verdict(r):
        if r.p_holm < 0.05 and r.ci95[1] < 0:
            return "worse"
        if -sesoi < r.ci90[0] and r.ci90[1] < sesoi:
            return "equivalent"
        return "inconclusive"
    out["verdict"] = out.apply(verdict, axis=1)
    return out


def pair_matrix(df: pd.DataFrame, outcome: str = PRIMARY, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """The 45 pairs of block-0 embedding models, description only: the paired mean difference A − B
    with its query-bootstrap 95 % CI, and no test."""
    _check_one_generator(df)
    Y = complete(wide(df, outcome, embedding_conditions(df)))
    pairs = list(combinations(Y.columns, 2))
    D = np.column_stack([Y[a] - Y[b] for a, b in pairs])
    bm = _weights(Y.index.to_numpy(), n_boot, seed) @ D / len(D)
    return pd.DataFrame({"A": [a for a, _ in pairs], "B": [b for _, b in pairs], "n": len(D),
                         "mean_diff": D.mean(axis=0), "ci95": [ci(bm[:, j]) for j in range(len(pairs))]})


# --------------------------------------------------------------------------- sensitivity conditions

def sensitivity(df: pd.DataFrame, metrics: tuple[str, ...] = ("hit@5", PRIMARY), n_boot: int = 2000,
                seed: int = 0) -> pd.DataFrame:
    """One line per sensitivity condition, next to the roster model it re-runs: the mean of each
    metric under both, and the paired difference with its query-bootstrap 95% CI."""
    rows = []
    for base, spec in config.SENSITIVITY.items():
        ws = [wide(df, m, [base, spec.key]) for m in metrics]
        if any(w.shape[1] < 2 for w in ws):
            continue
        idx = complete(pd.concat(ws, axis=1)).index
        B = boot_indices(len(idx), n_boot, seed)
        row = {"condition": spec.key, "base": base, "n_queries": len(idx)}
        for m, w in zip(metrics, ws):
            x, x0 = w.loc[idx, spec.key].to_numpy(float), w.loc[idx, base].to_numpy(float)
            d = x - x0
            row |= {f"{m}_base": x0.mean(), m: x.mean(), f"{m}_diff": d.mean(), f"{m}_diff_ci95": ci(d[B].mean(axis=1))}
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- HF: predictive validity

def _centered(X: np.ndarray, Y: np.ndarray):
    return X - X.mean(axis=1, keepdims=True), Y - Y.mean(axis=1, keepdims=True)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _assoc(X: np.ndarray, Y: np.ndarray) -> dict:
    dx, dy = _centered(X, Y)
    xbar = np.repeat(X.mean(axis=1, keepdims=True), X.shape[1], axis=1)
    # within-between (Mundlak) by OLS: y ~ 1 + (x - xbar_q) + xbar_q
    D = np.column_stack([np.ones(X.size), dx.ravel(), xbar.ravel()])
    beta, *_ = np.linalg.lstsq(D, Y.ravel(), rcond=None)
    r = _corr(X, Y)
    r_rm = _corr(dx, dy)
    return {"pearson_r": r, "r_rm": r_rm, "R2_pooled": r ** 2, "R2_within": r_rm ** 2,
            "beta_within": float(beta[1]), "beta_between": float(beta[2])}


def predictive_validity(df: pd.DataFrame, metric: str, outcome: str = PRIMARY, n_boot: int = 2000,
                        seed: int = 0) -> dict:
    """Pooled Pearson r (point-biserial for Hit), Kendall tau-b, repeated-measures correlation
    (Bakdash & Marusich 2017), within/between slopes (Bell & Jones 2015), R² pooled/within,
    ICC(1) of the outcome, and the share of queries whose metric varies across conditions."""
    conds = retriever_conditions(df)
    Xw, Yw = wide(df, metric, conds), wide(df, outcome, conds)
    idx = complete(pd.concat([Xw.add_prefix("x_"), Yw.add_prefix("y_")], axis=1)).index
    X, Y = Xw.loc[idx].to_numpy(float), Yw.loc[idx].to_numpy(float)
    point = _assoc(X, Y)
    point["kendall_tau_b"] = float(sps.kendalltau(X.ravel(), Y.ravel(), variant="b").statistic)
    B = boot_indices(len(X), n_boot, seed)
    boots: dict[str, list[float]] = {k: [] for k in ("pearson_r", "r_rm", "R2_pooled", "R2_within", "beta_within", "beta_between")}
    for rows in B:
        a = _assoc(X[rows], Y[rows])
        for k in boots:
            boots[k].append(a[k])
    res = {"metric": metric, "outcome": outcome, "n_queries": len(X), "n_conditions": X.shape[1], **point}
    for k, v in boots.items():
        res[f"{k}_ci95"] = ci(np.array(v))
    res["icc1_outcome"] = icc1(Y)
    res["share_queries_metric_varies"] = float(np.mean(X.std(axis=1) > 0))
    if set(np.unique(X)) <= {0.0, 1.0} and set(np.unique(Y)) <= {0.0, 1.0}:
        res["P(correct|hit)-P(correct|miss)"] = float(Y[X == 1].mean() - Y[X == 0].mean()) if (X == 0).any() and (X == 1).any() else None
    return res


def risk_difference(df: pd.DataFrame, metric: str = "hit@5", outcome: str = PRIMARY,
                    query_set: str = "confirmation", cluster: str = "query", n_boot: int = 5000,
                    seed: int = 0) -> dict:
    """The main question's estimate β_W = P(correct | hit) − P(correct | miss) within the same query:
    the slope of a linear probability model with query fixed effects over the 11 retriever
    conditions, with a cluster-bootstrap 95 % CI. `cluster="document"` resamples documents instead
    of queries, the robustness row."""
    _check_one_generator(df)
    df = _query_set(df, query_set)
    (X, Y), idx, conds = _paired(df, [metric, outcome], retriever_conditions(df))
    dx, dy = _centered(X, Y)
    units = _units(df, idx, cluster)
    point, boots = _fe_ols(dx[..., None], dy, _weights(units, n_boot, seed))
    return {"metric": metric, "outcome": outcome, "query_set": query_set, "cluster": cluster,
            "n_queries": len(idx), "n_clusters": len(set(units)), "n_conditions": len(conds),
            "risk_difference": float(point[0]), "ci95": ci(boots[:, 0])}


def _auc_parts(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per query, over its (correct, incorrect) trial pairs: the pairs the metric orders right, ties
    counting half, and the number of pairs."""
    D = X[:, :, None] - X[:, None, :]
    P = Y[:, :, None] * (1 - Y[:, None, :])
    return (P * ((D > 0) + 0.5 * (D == 0))).sum(axis=(1, 2)), P.sum(axis=(1, 2))


def metric_comparison(df: pd.DataFrame, metrics: tuple[str, ...] = METRICS, outcome: str = PRIMARY,
                      query_set: str = "confirmation", n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """The metric comparison: each metric's within-query AUC, the probability that it ranks a
    correct trial above an incorrect one of the same query, over the 11 retriever conditions. Each
    other metric's AUC difference to Hit@5 has a paired query-bootstrap 95 % CI and a
    verdict: better (CI above 0) / equivalent (CI inside ±AUC_MARGIN) / inconclusive."""
    _check_one_generator(df)
    if "hit@5" not in metrics:
        raise ValueError("the metric comparison contrasts every metric with hit@5; include it")
    df = _query_set(df, query_set)
    (Y, *Xs), idx, conds = _paired(df, [outcome, *metrics], retriever_conditions(df))
    W = _weights(idx.to_numpy(), n_boot, seed)
    parts = [_auc_parts(X, Y) for X in Xs]
    auc = [num.sum() / den.sum() for num, den in parts]
    boots = [(W @ num) / (W @ den) for num, den in parts]
    ref = metrics.index("hit@5")
    rows = []
    for j, m in enumerate(metrics):
        row = {"metric": m, "n_queries": len(idx), "n_conditions": len(conds), "query_set": query_set,
               "auc": float(auc[j]), "auc_ci95": ci(boots[j]), "diff_vs_hit5": np.nan, "diff_ci95": None,
               "verdict": None}
        if j != ref:
            lo, hi = ci(boots[j] - boots[ref])
            row |= {"diff_vs_hit5": float(auc[j] - auc[ref]), "diff_ci95": [lo, hi],
                    "verdict": "better" if lo > 0 else "equivalent" if -AUC_MARGIN < lo and hi < AUC_MARGIN
                    else "inconclusive"}
        rows.append(row)
    return pd.DataFrame(rows)


def bridge(df: pd.DataFrame, metric: str = "hit@5", outcome: str = PRIMARY, query_set: str = "confirmation",
           n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """The bridge: each block-0 embedding model's effect on correctness against the best one, in a
    linear probability model with query fixed effects, once in total and once with Hit@5 held
    fixed. The share of the total effect that runs through Hit@5, 1 − adjusted/total, is reported
    only where the total effect is at least FREEDMAN_SE bootstrap SEs (Freedman et al. 1992). It is
    no causal mediation: Hit@5 is itself a consequence of the model."""
    _check_one_generator(df)
    df = _query_set(df, query_set)
    (X, Y), idx, conds = _paired(df, [metric, outcome], embedding_conditions(df))
    best = conds[int(np.argmax(Y.mean(axis=0)))]
    others = [c for c in conds if c != best]
    dummies = np.eye(len(conds))[:, [conds.index(c) for c in others]]
    Zc = np.broadcast_to(dummies - dummies.mean(axis=0), (len(idx), *dummies.shape))
    dx, dy = _centered(X, Y)
    W = _weights(idx.to_numpy(), n_boot, seed)
    total, total_b = _fe_ols(Zc, dy, W)
    adj, adj_b = _fe_ols(np.concatenate([Zc, dx[..., None]], axis=2), dy, W)
    rows = []
    for j, m in enumerate(others):
        se = float(total_b[:, j].std(ddof=1))
        gate = bool(abs(total[j]) >= FREEDMAN_SE * se)
        rows.append({"model": m, "total": float(total[j]), "total_se": se, "total_ci95": ci(total_b[:, j]),
                     "adjusted": float(adj[j]), "adjusted_ci95": ci(adj_b[:, j]), "freedman": gate,
                     "share": float(1 - adj[j] / total[j]) if gate else np.nan,
                     "share_ci95": ci(1 - adj_b[:, j] / total_b[:, j]) if gate else None})
    out = pd.DataFrame(rows)
    out.attrs |= {"reference": best, "metric": metric, "query_set": query_set, "n_queries": len(idx),
                  "hit_coef": float(adj[-1]), "hit_coef_ci95": ci(adj_b[:, -1])}
    return out


def disattenuate(r: float, reliability: float) -> float:
    """Spearman (1904) correction for attenuation by judge unreliability."""
    return r / np.sqrt(reliability) if reliability > 0 else float("nan")


# --------------------------------------------------------------------------- TF2: saturation

def _pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted isotonic (non-decreasing) regression, pool-adjacent-violators."""
    blocks = [[yi, wi, 1] for yi, wi in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            y1, w1, n1 = blocks[i]
            y2, w2, n2 = blocks[i + 1]
            blocks[i] = [(y1 * w1 + y2 * w2) / (w1 + w2), w1 + w2, n1 + n2]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[b[0]] * b[2] for b in blocks])


def saturation(df: pd.DataFrame, outcome: str = PRIMARY, k: int = 5, sesoi: float = SESOI,
               n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Query-adjusted answer quality per rank of the first gold chunk (1..k, 'miss'), the isotonic
    curve, and a TOST of every level against rank 1 (evaluation-design.md §5.3)."""
    _check_one_generator(df)
    t = df[_retriever_trials(df)].dropna(subset=[outcome]).copy()
    t["level"] = t.first_gold_rank.where(t.first_gold_rank <= k).fillna(k + 1).astype(int)  # k+1 = miss
    grand = t[outcome].mean()
    t["y_adj"] = t[outcome] - t.groupby("query_id")[outcome].transform("mean") + grand
    levels = list(range(1, k + 2))
    qids = t.query_id.unique()
    groups = {q: g for q, g in t.groupby("query_id")[["level", "y_adj"]]}

    def level_means(sample_q):
        g = pd.concat([groups[q] for q in sample_q])
        s = g.groupby("level").y_adj.agg(["mean", "size"])
        return s.reindex(levels)

    base = level_means(qids)
    rng = np.random.default_rng(seed)
    boots = np.full((n_boot, len(levels)), np.nan)
    for i in range(n_boot):
        bm = level_means(rng.choice(qids, len(qids), replace=True))["mean"].to_numpy()
        boots[i] = bm
    # isotonic over quality order miss < k < ... < 1
    order = levels[::-1]
    m, n = base.loc[order, "mean"].to_numpy(), base.loc[order, "size"].fillna(0).to_numpy()
    ok = ~np.isnan(m)
    iso = np.full(len(order), np.nan)
    iso[ok] = _pava(m[ok], n[ok])
    iso = dict(zip(order, iso))
    rows = []
    for j, lv in enumerate(levels):
        diff = boots[:, j] - boots[:, 0]
        lo90, hi90 = ci(diff, 0.90) if j else [0.0, 0.0]
        rows.append({"level": "miss" if lv == k + 1 else lv, "n_trials": int(base.loc[lv, "size"]) if not np.isnan(base.loc[lv, "size"]) else 0,
                     "mean_adj": base.loc[lv, "mean"], "ci95": ci(boots[:, j]), "isotonic": iso[lv],
                     "diff_vs_rank1": base.loc[lv, "mean"] - base.loc[1, "mean"], "diff_ci90": [lo90, hi90],
                     "equivalent_to_rank1": bool(-sesoi < lo90 and hi90 < sesoi) if j else True})
    out = pd.DataFrame(rows)
    eq = [r["level"] for r in rows if r["level"] != "miss" and r["equivalent_to_rank1"]]
    # saturation level: the worst rank r* such that every rank 1..r* is equivalent to rank 1
    r_star = 1
    for lv in range(2, k + 1):
        if lv in eq:
            r_star = lv
        else:
            break
    out.attrs["saturation_rank"] = r_star
    return out


# --------------------------------------------------------------------------- the pre-registered set

def pre_registered(df: pd.DataFrame, outcome: str = PRIMARY, n_boot: int = 5000, n_perm: int = 10000,
                   seed: int = 0) -> dict[tuple[str, str], dict]:
    """Review board recommendation 5, once per (dataset, generator): the main question on the
    confirmation queries with all queries as secondary (`*_all`), the document bootstrap where the
    dataset has documents (RepLiQA), and the model comparison on all queries, its 9 contrasts also
    on the confirmation queries alone (r4/experiment-auditor.md §1)."""
    out = {}
    for (dataset, generator), g in df.groupby(["dataset", "generator"], sort=False):
        kw = {"outcome": outcome, "n_boot": n_boot, "seed": seed}
        has_docs = "document_id" in g and g.document_id.notna().all()
        out[(dataset, generator)] = {
            "risk_difference": risk_difference(g, **kw),
            "risk_difference_all": risk_difference(g, query_set="all", **kw),
            "risk_difference_documents": risk_difference(g, cluster="document", **kw) if has_docs else None,
            "bridge": bridge(g, **kw),
            "bridge_all": bridge(g, query_set="all", **kw),
            "metric_comparison": metric_comparison(g, **kw),
            "metric_comparison_all": metric_comparison(g, query_set="all", **kw),
            "vs_best": vs_best(g, n_perm=n_perm, **kw),
            "vs_best_confirmation": vs_best(g, query_set="confirmation", n_perm=n_perm, **kw),
            "pair_matrix": pair_matrix(g, **kw)}
    return out
