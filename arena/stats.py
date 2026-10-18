"""Analysis plan (evaluation-design.md §5, frozen by spec §9) over trials.parquet.

Ground rules implemented here:
- the query is the resampling unit (cluster bootstrap over queries; Field & Welsh, JRSS B 2007);
- Oracle and No-Context enter only the headroom analysis; correlations use the 11 retriever
  conditions (embedding models + BM25);
- a sensitivity condition (config.SENSITIVITY) enters no analysis but `sensitivity`;
- every pre-registered analysis stays on block 0; block 1 adds models only (spec amendments §4.4);
- every analysis runs per dataset, per outcome and per generator (spec amendments §0); only
  `ranking_agreement` sets the generators side by side (§2.3).

Intervals are bootstrap percentile intervals (the plan names BCa as standard with percentile as
control; percentile is used throughout here for the clustered case).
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
MIN_HEADROOM = 0.20  # a headroom CI below it answers TF1 in correctness points (spec amendments §2.3)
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


def boot_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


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

    def verdict(r):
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
    out["verdict"] = out.apply(verdict, axis=1)
    return out


# --------------------------------------------------------------------------- across generators

def ranking_agreement(df: pd.DataFrame, outcome: str = PRIMARY, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Kendall's τ-b between each pair of generators' rankings of the block-0 embedding models by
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


def compare_metrics(df: pd.DataFrame, metrics: list[str], outcome: str = PRIMARY, n_boot: int = 2000,
                    seed: int = 0) -> pd.DataFrame:
    """ΔR² (pooled and within) for every metric pair, on the same resamples (§5.1 step 4)."""
    conds = retriever_conditions(df)
    mats = {m: wide(df, m, conds) for m in metrics}
    Yw = wide(df, outcome, conds)
    idx = complete(pd.concat([Yw] + list(mats.values()), axis=1)).index
    Y = Yw.loc[idx].to_numpy(float)
    Xs = {m: w.loc[idx].to_numpy(float) for m, w in mats.items()}
    B = boot_indices(len(Y), n_boot, seed)
    rows = []
    for a, b in combinations(metrics, 2):
        pa, pb = _assoc(Xs[a], Y), _assoc(Xs[b], Y)
        dp, dw = [], []
        for r in B:
            xa, xb = _assoc(Xs[a][r], Y[r]), _assoc(Xs[b][r], Y[r])
            dp.append(xa["R2_pooled"] - xb["R2_pooled"])
            dw.append(xa["R2_within"] - xb["R2_within"])
        rows.append({"A": a, "B": b, "dR2_pooled": pa["R2_pooled"] - pb["R2_pooled"], "dR2_pooled_ci95": ci(np.array(dp)),
                     "dR2_within": pa["R2_within"] - pb["R2_within"], "dR2_within_ci95": ci(np.array(dw))})
    return pd.DataFrame(rows)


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
