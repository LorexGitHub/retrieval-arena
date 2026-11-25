"""Analysis plan (evaluation-design.md §5, frozen by spec §9) over trials.parquet.

Ground rules implemented here:
- the query is the resampling unit (cluster bootstrap over queries; Field & Welsh, JRSS B 2007);
- Oracle and No-Context enter only the headroom analysis; correlations use the 11 retriever
  conditions (embedding models + BM25);
- a sensitivity condition (config.SENSITIVITY) enters no analysis but `sensitivity`;
- every analysis uses the embedding models of blocks 0, 1 and 2 (`BLOCKS`; decision of 2026-11-06,
  spec amendments §4.4); `pre_registered(blocks=(0,))` gives block 0 alone as a sensitivity analysis;
- every analysis runs per dataset, per outcome and per generator (spec amendments §0); only
  `ranking_agreement` compares one generator with another (§2.3);
- the main question (risk difference, bridge, metric comparison) uses the 850 confirmation queries
  unless all 1,000 are asked for; the model comparison uses all 1,000 (spec amendments §7.1).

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
AUC_MARGIN = 0.02      # a metric is "equivalent" to Hit@5 if its AUC difference lies within ±0.02.
                       # A judgement, not a standard: at most 2 of 100 correct/incorrect pairs ordered
                       # differently. Thesis 3.6 justifies it; the appendix repeats the verdicts at 0.01
                       # and 0.03 (metric_comparison(margin=...)).
FREEDMAN_SE = 4        # the share explained is reported only for total effects of at least 4 SE
METRICS = ("hit@1", "hit@3", "hit@5", "mrr@5", "ndcg@5", "recall@5", "hit@10")
MIN_HEADROOM = 0.20  # a headroom CI below it answers TF1 in correctness points (spec amendments §2.3)
RETRIEVER_KINDS = ("embedding", "bm25")
BLOCKS = (0, 1, 2)  # every block enters every analysis (decision of 2026-11-06)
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


def _retriever_trials(df: pd.DataFrame, kinds: tuple[str, ...] = RETRIEVER_KINDS,
                      blocks: tuple[int, ...] = BLOCKS) -> pd.Series:
    """Trials of the retriever conditions in `blocks`; the sensitivity condition is never one."""
    return df.kind.isin(kinds) & df.block.isin(blocks)


def in_blocks(df: pd.DataFrame, blocks: tuple[int, ...]) -> pd.DataFrame:
    """The anchors and the retriever trials of `blocks`: the trials an analysis on those blocks sees."""
    return df[~df.kind.isin(RETRIEVER_KINDS) | df.block.isin(blocks)]


def retriever_conditions(df: pd.DataFrame, blocks: tuple[int, ...] = BLOCKS) -> list[str]:
    return sorted(df.loc[_retriever_trials(df, blocks=blocks), "condition"].unique())


def embedding_conditions(df: pd.DataFrame, blocks: tuple[int, ...] = BLOCKS) -> list[str]:
    return sorted(df.loc[_retriever_trials(df, ("embedding",), blocks), "condition"].unique())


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
    A, b = np.einsum("bq,qpr->bpr", W, XX), np.einsum("bq,qp->bp", W, Xy)
    full = np.linalg.matrix_rank(A) == A.shape[-1]   # a resample can lose a regressor's within-query variation
    boots = np.full(b.shape, np.nan)
    boots[full] = np.linalg.solve(A[full], b[full][..., None])[..., 0]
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

def headroom(df: pd.DataFrame, outcome: str = PRIMARY, sesoi: float = SESOI, n_boot: int = 5000,
             seed: int = 0) -> dict:
    """Headroom share H_c = (Q_c - Q_none) / (Q_oracle - Q_none), ratio of means over the same
    queries; spread S = H_best - H_worst over embedding models, best/worst re-chosen in every
    resample (against the winner's curse).

    Headroom first (spec amendments §2.3): if the headroom's CI lies partly below MIN_HEADROOM, the
    ratio is unstable (Fieller 1954), so the shares and S are not reportable. TF1 is then answered by
    the same spread in correctness points, Q_best - Q_worst, read as evaluation-design.md §4.2 reads a
    difference: below the SESOI if its 90% CI is (TOST; the spread is never negative), above it if
    its 95% CI is, else inconclusive."""
    conds = ["no_context", "oracle"] + retriever_conditions(df)
    Y = complete(wide(df, outcome, conds))
    emb = [c for c in embedding_conditions(df) if c in Y.columns]
    M = Y.to_numpy(float)
    col = {c: i for i, c in enumerate(Y.columns)}
    emb_cols = [col[c] for c in emb]

    def shares(rows):
        m = M[rows].mean(axis=0)
        hr = m[col["oracle"]] - m[col["no_context"]]
        h = {c: (m[col[c]] - m[col["no_context"]]) / hr if hr != 0 else np.nan for c in Y.columns}
        e = np.array([h[c] for c in emb])
        q = m[emb_cols]
        return hr, h, np.nanmax(e) - np.nanmin(e), 1 - np.nanmax(e), q.max() - q.min()

    hr, h, spread, gap, points = shares(np.arange(len(M)))
    B = boot_indices(len(M), n_boot, seed)
    bh: dict[str, list[float]] = {c: [] for c in Y.columns}
    bhr: list[float] = []
    bs: list[float] = []
    bg: list[float] = []
    bp: list[float] = []
    for rows in B:
        a, b, s, g, p = shares(rows)
        bhr.append(a)
        bs.append(s)
        bg.append(g)
        bp.append(p)
        for c in Y.columns:
            bh[c].append(b[c])
    mean = {c: float(M[:, col[c]].mean()) for c in Y.columns}
    best = max(emb, key=mean.get)
    worst = min(emb, key=mean.get)
    headroom_ci95 = ci(np.array(bhr))
    points_ci95, points_ci90 = ci(np.array(bp)), ci(np.array(bp), 0.90)
    return {
        "n_queries": len(M), "outcome": outcome, "mean": mean,
        "headroom": float(hr), "headroom_ci95": headroom_ci95,
        "shares_reportable": headroom_ci95[0] >= MIN_HEADROOM,
        "share": {c: float(h[c]) for c in Y.columns if c not in ("oracle", "no_context")},
        "share_ci95": {c: ci(np.array(bh[c])) for c in Y.columns if c not in ("oracle", "no_context")},
        "spread_S": float(spread), "spread_ci95": ci(np.array(bs)), "best": best, "worst": worst,
        "spread_points": float(points), "spread_points_ci95": points_ci95, "spread_points_ci90": points_ci90,
        "spread_points_vs_sesoi": ("below" if points_ci90[1] < sesoi else "above" if points_ci95[0] > sesoi
                                   else "inconclusive"),
        "residual_gap": float(gap), "residual_gap_ci95": ci(np.array(bg)),
        "bm25_share": float(h["bm25"]) if "bm25" in h else None,
    }


def headroom_by_block(df: pd.DataFrame, outcome: str = PRIMARY, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Sub-question 1 per block, the consistency check of the analysis plan §6, for one generator's
    trials: the pooled S over every block, then S of each block's embedding models alone, with the
    standard deviation of the models' mean correctness. Below a pooled headroom lower bound of
    MIN_HEADROOM every value is Q_best − Q_worst instead (`scale`). A block *agrees* if its value lies
    inside the pooled estimate's 95% CI."""
    _check_one_generator(df)
    pooled = headroom(df, outcome, n_boot=n_boot, seed=seed)
    key, key_ci, scale = (("spread_S", "spread_ci95", "share") if pooled["shares_reportable"]
                          else ("spread_points", "spread_points_ci95", "points"))
    lo, hi = pooled[key_ci]
    rows = [{"block": "pooled", "n_models": len(embedding_conditions(df)), "scale": scale, "value": pooled[key],
             "ci95": pooled[key_ci], "sd_correctness": None, "inside_pooled_ci": None}]
    for b in sorted(set(df.loc[_retriever_trials(df, ("embedding",)), "block"])):
        models = embedding_conditions(df, (b,))
        r = headroom(in_blocks(df, (b,)), outcome, n_boot=n_boot, seed=seed)
        rows.append({"block": int(b), "n_models": len(models), "scale": scale, "value": r[key], "ci95": r[key_ci],
                     "sd_correctness": float(np.std([r["mean"][c] for c in models], ddof=1)) if len(models) > 1 else None,
                     "inside_pooled_ci": bool(lo <= r[key] <= hi)})
    return pd.DataFrame(rows)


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
    """TF1's confirmatory family: each embedding model against the one with the highest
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
    """Every pair of embedding models, description only: the paired mean difference A − B
    with its query-bootstrap 95 % CI, and no test."""
    _check_one_generator(df)
    Y = complete(wide(df, outcome, embedding_conditions(df)))
    pairs = list(combinations(Y.columns, 2))
    D = np.column_stack([Y[a] - Y[b] for a, b in pairs])
    bm = _weights(Y.index.to_numpy(), n_boot, seed) @ D / len(D)
    return pd.DataFrame({"A": [a for a, _ in pairs], "B": [b for _, b in pairs], "n": len(D),
                         "mean_diff": D.mean(axis=0), "ci95": [ci(bm[:, j]) for j in range(len(pairs))]})


# --------------------------------------------------------------------------- pairwise comparison

def pairwise(df: pd.DataFrame, outcome: str = PRIMARY, sesoi: float = SESOI, n_perm: int = 10000,
             n_boot: int = 5000, seed: int = 0, conditions: list[str] | None = None) -> pd.DataFrame:
    """Paired per-query differences for every pair of embedding models: sign-flip randomization
    p-value, bootstrap CIs (95 % and 90 %), Holm over the family, verdict
    better / equivalent / non-inferior / inconclusive (evaluation-design.md §4.2)."""
    conds = conditions or embedding_conditions(df)
    Y = complete(wide(df, outcome, conds))
    rng = np.random.default_rng(seed)
    B = boot_indices(len(Y), n_boot, seed)
    rows = []
    for a, b in combinations(Y.columns, 2):
        d = (Y[a] - Y[b]).to_numpy(float)
        obs = d.mean()
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
        perm = (signs * d).mean(axis=1)
        p = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
        bm = d[B].mean(axis=1)
        rows.append({"A": a, "B": b, "n": len(d), "mean_diff": obs, "p": p,
                     "ci95": ci(bm, 0.95), "ci90": ci(bm, 0.90)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_holm"] = holm(out.p.tolist())
    out["verdict"] = out.apply(_verdict, axis=1, sesoi=sesoi)
    return out


def _verdict(r: pd.Series, sesoi: float) -> str:
    lo95, hi95 = r.ci95
    lo90, hi90 = r.ci90
    if r.p_holm < 0.05 and lo95 > 0:
        return "A better"
    if r.p_holm < 0.05 and hi95 < 0:
        return "B better"
    if -sesoi < lo90 and hi90 < sesoi:
        return "equivalent"
    if hi95 < sesoi:
        return "B non-inferior"
    if lo95 > -sesoi:
        return "A non-inferior"
    return "inconclusive"


# --------------------------------------------------------------------------- across generators

def ranking_agreement(df: pd.DataFrame, outcome: str = PRIMARY, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Kendall's τ-b between each pair of generators' rankings of the embedding models by
    mean outcome, with a 95% CI from one query bootstrap that every generator shares. The generators
    rank the embedding models alike, attrs["alike"], if every pairwise lower bound lies above 0 (spec
    amendments §2.3)."""
    emb = embedding_conditions(df)
    gens = sorted(df.generator.unique())
    Y = complete(pd.concat({g: wide(df[df.generator == g], outcome, emb) for g in gens}, axis=1))
    M = {g: Y[g][emb].to_numpy(float) for g in gens}
    B = boot_indices(len(Y), n_boot, seed)
    boot_means = {g: np.array([m[rows].mean(axis=0) for rows in B]) for g, m in M.items()}

    def tau(x, y):
        return float(sps.kendalltau(x, y, variant="b").statistic)

    rows = []
    for a, b in combinations(gens, 2):
        boots = np.array([tau(x, y) for x, y in zip(boot_means[a], boot_means[b])])
        rows.append({"A": a, "B": b, "n_queries": len(Y), "tau": tau(M[a].mean(axis=0), M[b].mean(axis=0)),
                     "tau_ci95": ci(boots)})
    out = pd.DataFrame(rows)
    out.attrs["alike"] = bool(len(out)) and all(lo > 0 for lo, _ in out.tau_ci95)
    return out


def claims_table(claims: dict[str, dict[str, bool]]) -> pd.DataFrame:
    """Whether each claim holds for each configured generator. A claim holds only if it holds for
    every one of them, so no correction across generators is added (an intersection–union test;
    Berger, Technometrics 1982). `fails_for` names each generator for which it does not, a missing
    result included (spec amendments §2.3)."""
    gens = list(config.GENERATORS)
    rows = {}
    for claim, by_generator in claims.items():
        unknown = sorted(set(by_generator) - set(gens))
        if unknown:
            raise ValueError(f"claim {claim!r} names generators that are not configured: {unknown}")
        holds = {g: bool(by_generator.get(g, False)) for g in gens}
        rows[claim] = holds | {"holds": all(holds.values()), "fails_for": [g for g, h in holds.items() if not h]}
    return pd.DataFrame.from_dict(rows, orient="index")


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
                        seed: int = 0, blocks: tuple[int, ...] = BLOCKS) -> dict:
    """Pooled Pearson r (point-biserial for Hit), Kendall tau-b, repeated-measures correlation
    (Bakdash & Marusich 2017), within/between slopes (Bell & Jones 2015), R² pooled/within,
    ICC(1) of the outcome, and the share of queries whose metric varies across conditions."""
    conds = retriever_conditions(df, blocks)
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
    rd, _ = _risk_difference(df, metric, outcome, query_set, cluster, n_boot, seed)
    return rd


def _risk_difference(df, metric, outcome, query_set, cluster, n_boot, seed) -> tuple[dict, np.ndarray]:
    _check_one_generator(df)
    df = _query_set(df, query_set)
    (X, Y), idx, conds = _paired(df, [metric, outcome], retriever_conditions(df))
    dx, dy = _centered(X, Y)
    units = _units(df, idx, cluster)
    point, boots = _fe_ols(dx[..., None], dy, _weights(units, n_boot, seed))
    return {"metric": metric, "outcome": outcome, "query_set": query_set, "cluster": cluster,
            "n_queries": len(idx), "n_clusters": len(set(units)), "n_conditions": len(conds),
            "risk_difference": float(point[0]), "ci95": ci(boots[:, 0])}, boots[:, 0]


def replication(df: pd.DataFrame, metric: str = "hit@5", outcome: str = PRIMARY, n_boot: int = 5000,
                seed: int = 0) -> pd.DataFrame:
    """The replication prediction β_W(MIRAGE) < β_W(RepLiQA), because the generators answer more of
    MIRAGE without context (review board analysis plan, point 8; docs/analysis-plan.md). Pass the
    trials of both datasets; one row per generator, on the confirmation queries. The datasets are
    independent samples, each resampled on its own; the CI is that of the difference of the draws.
    Verdict: confirmed (95 % CI of MIRAGE − RepLiQA below 0) / contradicted (above 0) / inconclusive.
    Beside it, per dataset, P(correct | miss) over the retriever trials and No-Context's correctness
    on the same queries."""
    rows = []
    for generator, g in df.groupby("generator", sort=False):
        c = _query_set(g, "confirmation")
        miss = c[_retriever_trials(c) & (c[metric] == 0)]
        floor = {f"{name}_{col}": float(v) for name in ("repliqa", "mirage") for col, v in (
            ("p_correct_miss", miss.loc[miss.dataset == name, outcome].mean()),
            ("no_context", c.loc[(c.dataset == name) & (c.condition == "no_context")
                                 & c.query_id.isin(miss.query_id), outcome].mean()))}
        (rep, b_rep), (mir, b_mir) = (
            _risk_difference(g[g.dataset == name], metric, outcome, "confirmation", "query", n_boot, seed + i)
            for i, name in enumerate(("repliqa", "mirage")))
        lo, hi = ci(b_mir - b_rep)
        rows.append({"generator": generator, "repliqa": rep["risk_difference"], "mirage": mir["risk_difference"],
                     "difference": mir["risk_difference"] - rep["risk_difference"], "ci95": [lo, hi],
                     "verdict": "confirmed" if hi < 0 else "contradicted" if lo > 0 else "inconclusive", **floor})
    return pd.DataFrame(rows)


def _auc_parts(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per query, over its (correct, incorrect) trial pairs: the pairs the metric orders right, ties
    counting half, and the number of pairs."""
    D = X[:, :, None] - X[:, None, :]
    P = Y[:, :, None] * (1 - Y[:, None, :])
    return (P * ((D > 0) + 0.5 * (D == 0))).sum(axis=(1, 2)), P.sum(axis=(1, 2))


def metric_comparison(df: pd.DataFrame, metrics: tuple[str, ...] = METRICS, outcome: str = PRIMARY,
                      query_set: str = "confirmation", n_boot: int = 5000, seed: int = 0,
                      margin: float = AUC_MARGIN) -> pd.DataFrame:
    """The metric comparison: each metric's within-query AUC, the probability that it ranks a
    correct trial above an incorrect one of the same query, over the 11 retriever conditions. Each
    other metric's AUC difference to Hit@5 has a paired query-bootstrap 95 % CI and a
    verdict: better (CI above 0) / worse (CI below 0) / equivalent (CI inside ±AUC_MARGIN) /
    inconclusive."""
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
                    "verdict": "better" if lo > 0 else "worse" if hi < 0
                    else "equivalent" if -margin < lo and hi < margin else "inconclusive"}
        rows.append(row)
    return pd.DataFrame(rows)


def bridge(df: pd.DataFrame, metric: str = "hit@5", outcome: str = PRIMARY, query_set: str = "confirmation",
           n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """The bridge: each embedding model's effect on correctness against the best one, in a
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
    curve, and a TOST of every level against rank 1 (evaluation-design.md §5.3).

    The level effects are within-query (fixed-effects) estimates against rank 1, as `_fe_ols` gives
    β_W; `mean_adj` adds a constant that makes their trial-weighted mean the observed mean
    (ticket 23: subtracting query means and averaging per level pushed late hits in miss-heavy
    queries up)."""
    _check_one_generator(df)
    t = df[_retriever_trials(df)].dropna(subset=[outcome]).copy()
    t["level"] = t.first_gold_rank.where(t.first_gold_rank <= k).fillna(k + 1).astype(int)  # k+1 = miss
    levels = list(range(1, k + 2))
    y = wide(t, outcome)
    Y, lv = y.to_numpy(float), wide(t, "level").to_numpy()
    seen = ~np.isnan(Y)

    def within(a):
        """Demeaned over each query's trials; cells without a trial stay 0."""
        m = seen.reshape(seen.shape + (1,) * (a.ndim - 2))
        a = np.where(m, a, 0.0)
        return np.where(m, a - a.sum(1, keepdims=True) / m.sum(1, keepdims=True), 0.0)

    # rank 1 is the reference; another level is estimable only if it varies within some query
    present = [1] + [l for l in levels[1:] if within((lv == l).astype(float)).any()]
    D = np.stack([lv == l for l in present], axis=-1).astype(float)       # queries × conditions × levels
    W = _weights(y.index.to_numpy(), n_boot, seed)
    point, boots = _fe_ols(within(D[..., 1:]), within(Y), W)
    beta = np.concatenate([[0.0], point])
    beta_b = np.concatenate([np.zeros((n_boot, 1)), boots], axis=1)
    # the constant: trial-weighted mean of the level means = observed mean correctness
    counts, ysum, n_q = D.sum(1), np.where(seen, Y, 0.0).sum(1), seen.sum(1)
    const = (ysum.sum() - counts.sum(0) @ beta) / n_q.sum()
    const_b = (W @ ysum - np.einsum("bl,bl->b", W @ counts, beta_b)) / (W @ n_q)
    level_mean, level_mean_b = const + beta, const_b[:, None] + beta_b
    n = counts.sum(0)
    # isotonic over quality order miss < k < ... < 1
    iso = dict(zip(present[::-1], _pava(level_mean[::-1], n[::-1])))
    rows = []
    for level in levels:
        r = {"level": "miss" if level == k + 1 else level, "n_trials": int((t.level == level).sum()), "mean_adj": np.nan, "ci95": [np.nan, np.nan],
             "isotonic": np.nan, "diff_vs_rank1": np.nan, "diff_ci90": [np.nan, np.nan], "equivalent_to_rank1": False}
        if level in present:
            j = present.index(level)
            lo90, hi90 = ci(beta_b[:, j], 0.90) if j else [0.0, 0.0]
            r |= {"mean_adj": level_mean[j], "ci95": ci(level_mean_b[:, j]),
                  "isotonic": iso[level], "diff_vs_rank1": beta[j], "diff_ci90": [lo90, hi90],
                  "equivalent_to_rank1": bool(-sesoi < lo90 and hi90 < sesoi) if j else True}
        rows.append(r)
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
                   seed: int = 0, blocks: tuple[int, ...] = BLOCKS) -> dict[tuple[str, str], dict]:
    """Review board recommendation 5, once per (dataset, generator): the main question on the
    confirmation queries with all queries as secondary (`*_all`), the document bootstrap where the
    dataset has documents (RepLiQA), and the model comparison on all queries, its contrasts also on
    the confirmation queries alone (r4/experiment-auditor.md §1). `blocks=(0,)` gives the scope
    before 2026-11-06 as a sensitivity analysis (analysis plan §10)."""
    out = {}
    for (dataset, generator), g in in_blocks(df, blocks).groupby(["dataset", "generator"], sort=False):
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


# --------------------------------------------------------------------------- the stability check

STOP_DELTA = 0.03        # |S_b − S_(b−1)| below this counts as stable (spec amendments §4.3)
STOP_HALF_WIDTH = 0.05   # and the half-width of S_b's 95% CI below this


def stopping_rule(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """The stability check (spec amendments §4.3, a report since 2026-11-06; it decides nothing): S,
    the repeated-measures correlation of Hit@5 with the verdict over every retriever condition so
    far, per generator: S0 on block 0, S1 on blocks 0–1, S2 on blocks 0–2. Step b is stable if
    |S_b − S_(b−1)| < STOP_DELTA and S_b's CI half-width < STOP_HALF_WIDTH; `attrs["stable"]` holds
    whether each step is stable for every generator. Pass the RepLiQA trials of every generator."""
    rows = []
    for gen, g in df.groupby("generator", sort=False):
        row = {"generator": gen}
        for b in range(len(BLOCKS)):
            s = predictive_validity(g, "hit@5", n_boot=n_boot, seed=seed, blocks=BLOCKS[:b + 1])
            row |= {f"S{b}": s["r_rm"], f"S{b}_ci95": s["r_rm_ci95"], f"n_conditions_{b}": s["n_conditions"],
                    f"S{b}_half_width": (s["r_rm_ci95"][1] - s["r_rm_ci95"][0]) / 2}
            if b:
                row[f"delta_{b}"] = row[f"S{b}"] - row[f"S{b - 1}"]
                row[f"stable_{b}"] = bool(abs(row[f"delta_{b}"]) < STOP_DELTA and row[f"S{b}_half_width"] < STOP_HALF_WIDTH)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["stable"] = {f"after block {b}": bool(out[f"stable_{b}"].all()) for b in range(1, len(BLOCKS))}
    return out


# --------------------------------------------------------------------------- size inside a family

MINILM_CONFOUND = "the step also changes input length: L6 reads 256 tokens, L12 128 (trial-run finding 1)"


def _ladders(df: pd.DataFrame) -> dict[str, list[str]]:
    """The embedding models of each ladder family present in `df`, smallest first."""
    specs = {s.key: s for s in config.roster()}
    present = set(embedding_conditions(df, blocks=(0, 1)))
    return {f: sorted((k for k in present if specs[k].family == f), key=lambda k: specs[k].n_parameters)
            for f in config.LADDERS}


def _shares(m: np.ndarray) -> np.ndarray:
    """Headroom shares of columns 2.. from means whose columns 0 and 1 are No-Context and Oracle."""
    return (m[..., 2:] - m[..., :1]) / (m[..., 1:2] - m[..., :1])


def size_ladders(df: pd.DataFrame, outcome: str = PRIMARY, sesoi: float = SESOI, n_perm: int = 10000,
                 n_boot: int = 5000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Size inside the families of config.LADDERS (spec amendments §5), for one dataset's trials of
    every generator, each generator on its own trials.

    Returns the points, one row per generator and model: the mean outcome and the headroom share
    with query-bootstrap 95% CIs, over the queries complete for the ladder and both anchors. And
    the steps, one row per generator and adjacent pair: the paired test of `pairwise` with A the
    larger model, Holm over every step of the generator."""
    sizes = {s.key: s.n_parameters for s in config.roster()}
    points, steps = [], []
    for gen, g in df.groupby("generator", sort=False):
        _check_one_generator(g)
        gen_steps = []
        for family, models in _ladders(g).items():
            if not models:
                continue
            Y = complete(wide(g, outcome, ["no_context", "oracle"] + models))
            M = Y.to_numpy(float)
            B = boot_indices(len(M), n_boot, seed)
            means, boots = M.mean(axis=0), np.stack([M[r].mean(axis=0) for r in B])
            for j, c in enumerate(models):
                points.append({"generator": gen, "family": family, "condition": c, "n_parameters": sizes[c],
                               "log10_size": np.log10(sizes[c]), "n_queries": len(M), outcome: means[j + 2],
                               f"{outcome}_ci95": ci(boots[:, j + 2]), "share": _shares(means)[j],
                               "share_ci95": ci(_shares(boots)[:, j])})
            for small, large in zip(models, models[1:]):
                step = pairwise(g, outcome, sesoi, n_perm, n_boot, seed, conditions=[large, small])
                gen_steps.append(step.assign(generator=gen, family=family,
                                             note=MINILM_CONFOUND if family == "all-MiniLM" else ""))
        if gen_steps:
            s = pd.concat(gen_steps, ignore_index=True)
            s["p_holm"] = holm(s.p.tolist())
            s["verdict"] = s.apply(_verdict, axis=1, sesoi=sesoi)
            steps.append(s)
    cols = ["generator", "family", "A", "B", "n", "mean_diff", "p", "ci95", "ci90", "p_holm", "verdict", "note"]
    return pd.DataFrame(points), pd.concat(steps, ignore_index=True)[cols] if steps else pd.DataFrame(columns=cols)


def size_scatter(df: pd.DataFrame, outcome: str = PRIMARY) -> pd.DataFrame:
    """Size against the mean outcome for every embedding model of blocks 0 and 1, one row per generator
    and model, with Spearman's ρ and n per generator in `attrs["spearman"]`. Descriptive only: the
    models are not a random sample of sizes (spec amendments §5)."""
    specs = {s.key: s for s in config.roster()}
    rows, rho = [], {}
    for gen, g in df.groupby("generator", sort=False):
        models = embedding_conditions(g, blocks=(0, 1))
        m = complete(wide(g, outcome, models)).mean()
        for c in models:
            rows.append({"generator": gen, "condition": c, "family": specs[c].family, "block": specs[c].block,
                         "n_parameters": specs[c].n_parameters, outcome: m[c]})
        rho[gen] = {"rho": float(sps.spearmanr([specs[c].n_parameters for c in models], m[models]).statistic),
                    "n": len(models)}
    out = pd.DataFrame(rows)
    out.attrs["spearman"] = rho
    return out
