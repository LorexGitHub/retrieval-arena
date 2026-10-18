"""Stages `annotate` and `agreement`: blind manual labels for judge validation (spec §7).

`annotate --make`  draws 30 development + 120 validation trials, stratified across conditions,
                   in shuffled order, and writes annotation.csv WITHOUT condition or judge verdict.
`annotate`         interactive labelling in the terminal (resumable), or fill the `human_correct`
                   column of annotation.csv in Excel with 1 / 0.
`agreement`        Cohen's kappa of the panel (validation set) with a query-bootstrap CI, percent
                   agreement, confusion matrix, kappa per judge, Fleiss' kappa among the judges over
                   every trial, and the tie-break judge's test-retest rate if `retest` was run.
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np
import pandas as pd

from . import config
from .datasets import Dataset
from .io import Appender, read_jsonl, trial_key
from .judge import judge_one, panels, verdict_column

DEV_N, VAL_N = 30, 120


def stratified_sample(trials: pd.DataFrame, n: int, seed: int, exclude: frozenset | set = frozenset()) -> pd.DataFrame:
    """Round-robin over conditions so every condition is (nearly) equally represented;
    at most one trial per query per set, to spread over queries."""
    rng = random.Random(seed)
    pool = trials[~trials.apply(lambda r: (r.query_id, r.condition, r.generator) in exclude, axis=1)]
    by_cond = {c: g.sample(frac=1, random_state=rng.randrange(1 << 30)).to_dict("records")
               for c, g in pool.groupby("condition")}
    conds = sorted(by_cond)
    picked: list[dict] = []
    used_q: set = set()
    while len(picked) < n and any(by_cond.values()):
        progressed = False
        for c in conds:
            if len(picked) >= n:
                break
            j = next((i for i, r in enumerate(by_cond[c]) if r["query_id"] not in used_q), None)
            if j is None:
                continue
            r = by_cond[c].pop(j)
            picked.append(r)
            used_q.add(r["query_id"])
            progressed = True
        if not progressed:
            used_q = set()  # fewer queries than items: allow a further trial per query
    return pd.DataFrame(picked)


def make(ds: Dataset, seed: int = config.ANNOTATION_SEED) -> str:
    d = config.dataset_dir(ds.name)
    trials = pd.read_parquet(d / "trials.parquet")
    trials = trials[trials.judge_status == "ok"]
    dev = stratified_sample(trials, DEV_N, seed)
    val = stratified_sample(trials, VAL_N, seed + 1, exclude=set(_trial_keys(dev)))
    dev["set"], val["set"] = "dev", "val"
    both = pd.concat([dev, val]).sample(frac=1, random_state=seed).reset_index(drop=True)
    qmap = {q["qid"]: q for q in ds.queries}
    both["item"] = range(1, len(both) + 1)
    both["question"] = both.query_id.map(lambda q: qmap[q]["query"])
    both["reference"] = both.query_id.map(lambda q: " | ".join(qmap[q]["answers"]))
    key = both[["item", "set", "query_id", "condition", "generator", "judge_correct"]]
    key.to_csv(d / "annotation_key.csv", index=False)  # do not open while annotating
    sheet = both[["item", "set", "question", "reference", "answer"]].copy()
    sheet["human_correct"] = ""
    path = d / "annotation.csv"
    if path.exists():
        raise FileExistsError(f"{path} exists; delete it deliberately to redraw the sample")
    sheet.to_csv(path, index=False)
    return str(path)


def interactive(ds: Dataset) -> None:
    path = config.dataset_dir(ds.name) / "annotation.csv"
    sheet = pd.read_csv(path, dtype={"human_correct": "object"})
    todo = sheet[sheet.human_correct.isna() | (sheet.human_correct.astype(str).str.strip() == "")]
    print(f"{len(todo)} of {len(sheet)} items left. Answer 1 = correct, 0 = incorrect, s = skip, q = quit.\n")
    for idx, r in todo.iterrows():
        print("=" * 80)
        print(f"Item {r['item']}\nQUESTION:  {r['question']}\nREFERENCE: {r['reference']}\nANSWER:    {r['answer']}")
        while True:
            v = input("correct? [1/0/s/q] ").strip().lower()
            if v in ("1", "0", "s", "q"):
                break
        if v == "q":
            break
        if v in ("1", "0"):
            sheet.loc[idx, "human_correct"] = v
            sheet.to_csv(path, index=False)
    print("saved", path)


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def fleiss_kappa(ratings: np.ndarray) -> float:
    """Fleiss (1971) kappa of binary calls; rows = items, columns = raters, every cell 0 or 1."""
    r = np.asarray(ratings, float)
    n, k = r.shape
    ones = r.sum(axis=1)
    p_item = (ones * (ones - 1) + (k - ones) * (k - ones - 1)) / (k * (k - 1))
    p1 = ones.sum() / (n * k)
    pe = p1 ** 2 + (1 - p1) ** 2
    return float((p_item.mean() - pe) / (1 - pe)) if pe < 1 else float("nan")


def judge_agreement(votes: pd.DataFrame) -> dict:
    """Fleiss' kappa among the judges (spec amendments §1.3), one column per judge, over the trials on
    which every judge gave a valid vote; none for a panel of one."""
    full = votes.dropna()
    kappa = round(fleiss_kappa(full.to_numpy()), 3) if votes.shape[1] > 1 and len(full) else None
    return {"fleiss_kappa": kappa, "n_trials": len(full)}


def _trial_keys(key: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(qid, condition, generator) per row; a key drawn before spec amendments §0 has no generator."""
    gens = key.generator if "generator" in key else [config.LEGACY_GENERATOR] * len(key)
    return list(zip(key.query_id, key.condition, gens))


def current_verdicts(ds: Dataset, key: pd.DataFrame) -> pd.DataFrame:
    """The key with each judge's vote and the panel verdict (judge_correct) taken from the current
    judgments.jsonl: after a judge-prompt revision and re-judge (spec §7), agreement must use the
    revised verdicts, not the ones frozen into the key when the sample was drawn."""
    keys = _trial_keys(key)
    panel = panels(read_jsonl(config.dataset_dir(ds.name) / "judgments.jsonl"), keys)
    out = key.copy()
    for j in config.JUDGES:
        out[verdict_column(j)] = pd.to_numeric(pd.Series([panel[k].votes[j] for k in keys], index=key.index))
    out["judge_correct"] = pd.to_numeric(pd.Series([panel[k].correct for k in keys], index=key.index))
    return out


def agreement(ds: Dataset, n_boot: int = 5000, seed: int = 0) -> dict:
    d = config.dataset_dir(ds.name)
    sheet = pd.read_csv(d / "annotation.csv")
    key = current_verdicts(ds, pd.read_csv(d / "annotation_key.csv"))
    m = sheet.merge(key, on=["item", "set"])
    m = m[m.human_correct.notna() & m.judge_correct.notna()].copy()
    m["human_correct"] = m.human_correct.astype(int)
    out: dict[str, Any] = {}
    for s in ("dev", "val"):
        x = m[m.set == s]
        if x.empty:
            continue
        h, j = x.human_correct.to_numpy(), x.judge_correct.astype(int).to_numpy()
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(x), len(x))  # one trial per query per set, so trial = query
            boots.append(cohen_kappa(h[idx], j[idx]))
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        out[s] = {"n": int(len(x)), "kappa": round(cohen_kappa(h, j), 3), "kappa_95ci": [round(lo, 3), round(hi, 3)],
                  "percent_agreement": round(float(np.mean(h == j)), 3),
                  "confusion(human x judge)": pd.crosstab(x.human_correct, x.judge_correct.astype(int)).to_dict(),
                  "passes_floor_0.667": bool(cohen_kappa(h, j) >= 0.667)}
        out[s]["by_condition_agreement"] = x.assign(agree=(h == j)).groupby("condition").agree.mean().round(2).to_dict()
        out[s]["kappa_by_judge"] = {}
        for judge in config.JUDGES:
            y = x[x[verdict_column(judge)].notna()]
            out[s]["kappa_by_judge"][judge] = {"n": len(y), "kappa": round(cohen_kappa(
                y.human_correct, y[verdict_column(judge)]), 3)}
    judgments = list(read_jsonl(d / "judgments.jsonl"))
    every = panels(judgments, {trial_key(r) for r in judgments})
    out["among_judges"] = judge_agreement(pd.DataFrame([p.votes for p in every.values()], columns=list(config.JUDGES)))
    rt = d / "retest.jsonl"
    if rt.exists():
        re_v = {trial_key(r): r["correct"] for r in read_jsonl(rt)}
        tie_break = key[verdict_column(config.JUDGES[0])]  # the retest re-asks the tie-break judge
        pairs = [(s, re_v[k] == j) for s, k, j in zip(key.set, _trial_keys(key), tie_break) if k in re_v]
        same = [s for _, s in pairs]
        same_val = [s for st, s in pairs if st == "val"]
        out["test_retest_identical"] = round(float(np.mean(same)), 3) if same else None  # dev + val
        out["test_retest_identical_val"] = round(float(np.mean(same_val)), 3) if same_val else None  # spec §7
        out["test_retest_n_val"] = len(same_val)
    return out


def retest(ds: Dataset, llm) -> int:
    """The tie-break judge re-scores the annotated items (test-retest, spec §7)."""
    d = config.dataset_dir(ds.name)
    key = pd.read_csv(d / "annotation_key.csv")
    gens = {trial_key(g): g for g in read_jsonl(d / "generations.jsonl")}
    qmap = {q["qid"]: q for q in ds.queries}
    done = {trial_key(r) for r in read_jsonl(d / "retest.jsonl")}
    n = 0
    with Appender(d / "retest.jsonl") as w:
        for qid, cond, gen in _trial_keys(key):
            if (qid, cond, gen) in done:
                continue
            g, q = gens[(qid, cond, gen)], qmap[qid]
            v = judge_one(llm, q["query"], q["answers"], g["answer"])
            w.write({"qid": qid, "condition": cond, "generator": gen, "judge": v["judge"], "correct": v["correct"],
                     "status": v["status"]})
            n += 1
    return n
