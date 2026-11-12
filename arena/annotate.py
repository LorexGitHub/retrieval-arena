"""Stages `annotate` and `agreement`: blind manual labels for judge validation (spec §7).

`annotate --make`        draws the label sample of spec amendments §3.2 from the exploration queries of
                         both datasets into data/v2/labels/annotation.csv; condition, generator and
                         dataset go only into annotation_key.csv. Needs no verdict.
`annotate --make-rater`  writes annotation_<NAME>.csv: the same items in an order of the rater's own (§3.3).
`annotate`               interactive labelling in the terminal (resumable), or fill the `human_correct`
                         column of a sheet in Excel with 1 / 0. Raters follow docs/labelling-rule.md.
`make`                   the trial run's per-dataset sample of 30 dev + 120 val trials, the one `agreement`
                         reads for now.
`agreement`              judge validation (spec amendments §3.4): every rater sheet, the human majority, kappa
                         of the panel and of each judge against it with query-bootstrap CIs, agreement among
                         raters, kappa per generator and dataset with the caveat rule, Fleiss' kappa among the
                         judges over every trial, the tie-break judge's test-retest rate if `retest` was run,
                         and the outcome of §1.3.
"""
from __future__ import annotations

import itertools
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config, datasets
from .datasets import Dataset
from .io import Appender, read_jsonl, trial_key
from .judge import judge_one, panels, verdict_column

DEV_N, VAL_N = 30, 120
PER_GENERATOR = {"repliqa": 35, "mirage": 15}  # label-sample trials per generator and dataset (§3.2)
DEV_PER_GENERATOR = 10                         # of each generator's 50; the other 40 are val
NO_CONTEXT_WEIGHT = 4                          # No-Context sets the floor of every headroom share (2026-11-12)
SHEET = ["item", "set", "question", "reference", "answer", "human_correct"]
KEY = ["item", "set", "dataset", "query_id", "condition", "generator"]
RATER_NAME = re.compile(r"[A-Za-z0-9_-]+")
AUTHOR = "author"   # annotation.csv holds the author's labels (§3.3)
KAPPA_FLOOR = 0.667  # the panel passes judge validation at or above it (spec amendments §1.3)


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


def block_0() -> set[str]:
    """The conditions of block 0: anchors, BM25 and the roster, without the sensitivity condition."""
    return {*config.ANCHORS, config.BM25_KEY, *(s.key for s in config.ROSTER),
            *(s.key for s in config.FALLBACKS.values())}


def allocate(n: int, conditions: list[str], used: Counter, rng: random.Random) -> dict[str, int]:
    """n trials over the conditions, No-Context weighted NO_CONTEXT_WEIGHT times, by largest remainder. Ties go to the
    conditions least used so far, so the whole sample stays as even as the counts allow."""
    weights = {c: NO_CONTEXT_WEIGHT if c == "no_context" else 1 for c in conditions}
    quota = {c: Fraction(n * w, sum(weights.values())) for c, w in weights.items()}
    counts = {c: int(q) for c, q in quota.items()}
    ties = sorted(conditions, key=lambda c: (counts[c] - quota[c], used[c], rng.random()))
    for c in ties[:n - sum(counts.values())]:
        counts[c] += 1
    return counts


def draw(pool: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The label sample of spec amendments §3.2 from a pool of trials (dataset, query_id, condition,
    generator, ...): PER_GENERATOR trials per generator and dataset, spread over the conditions by
    `allocate`, each query at most once while the pool allows, and DEV_PER_GENERATOR dev trials per
    generator split at random within the dataset strata. Adds the column `set`."""
    rng = random.Random(seed)
    pool = pool.sort_values(["dataset", "generator", "condition", "query_id"])
    used_conditions: Counter = Counter()
    used_queries: set = set()
    picked: list[dict] = []
    for g in config.GENERATORS:
        for name, n in PER_GENERATOR.items():
            rows = pool[(pool.generator == g) & (pool.dataset == name)].to_dict("records")
            if not rows:
                raise ValueError(f"no exploration trials of {g} on {name}: generate them first")
            rng.shuffle(rows)
            n_dev = Fraction(DEV_PER_GENERATOR * n, sum(PER_GENERATOR.values()))
            assert n_dev.denominator == 1, "the dev trials must split evenly over the datasets"
            stratum: list[dict] = []
            for c, k in allocate(n, sorted({r["condition"] for r in rows}), used_conditions, rng).items():
                cell = sorted((r for r in rows if r["condition"] == c),
                              key=lambda r: (name, r["query_id"]) in used_queries)  # stable: unused queries first
                if len(cell) < k:
                    raise ValueError(f"{name}: {g} has {len(cell)} trials of {c}, the sample needs {k}")
                stratum += cell[:k]
                used_queries |= {(name, r["query_id"]) for r in cell[:k]}
                used_conditions[c] += k
            dev = set(rng.sample(range(n), int(n_dev)))
            picked += [{**r, "set": "dev" if i in dev else "val"} for i, r in enumerate(stratum)]
    return pd.DataFrame(picked)


def dev_first(sets: pd.Series, rng: random.Random) -> list[int]:
    """Row positions in shuffled order, dev items first: raters calibrate on them (§3.3)."""
    dev = [i for i, s in enumerate(sets) if s == "dev"]
    val = [i for i, s in enumerate(sets) if s != "dev"]
    rng.shuffle(dev)
    rng.shuffle(val)
    return dev + val


def make_sample(seed: int = config.ANALYSIS_SEED) -> Path:
    """Draws the §3.2 sample from the exploration generations of both datasets."""
    d = config.labels_dir()
    sheet_path, key_path = d / "annotation.csv", d / "annotation_key.csv"
    for p in (sheet_path, key_path):
        if p.exists():
            raise FileExistsError(f"{p} exists; delete it deliberately to redraw the sample")
    conditions, queries, pool = block_0(), {}, []
    for name in PER_GENERATOR:
        queries[name] = {q["qid"]: q for q in datasets.load(name, "exploration").queries}
        gens = {trial_key(r): r for r in read_jsonl(config.dataset_dir(name) / "generations.jsonl")}  # later lines win
        trials = [{"dataset": name, "query_id": qid, "condition": c, "generator": g, "answer": r["answer"]}
                  for (qid, c, g), r in gens.items()
                  if qid in queries[name] and c in conditions and g in config.GENERATORS]
        expected = len(queries[name]) * len({t["condition"] for t in trials})
        for g in config.GENERATORS:  # all three generators answer first (§3.2); a redraw is refused later
            missing = expected - sum(t["generator"] == g for t in trials)
            if missing:
                raise ValueError(f"{name}: {g} has not answered {missing} exploration trials; generate them first")
        pool += trials
    sample = draw(pd.DataFrame(pool, columns=["dataset", "query_id", "condition", "generator", "answer"]), seed)
    sample = sample.iloc[dev_first(sample.set, random.Random(seed))].reset_index(drop=True)
    sample["item"] = range(1, len(sample) + 1)
    q = [queries[name][qid] for name, qid in zip(sample.dataset, sample.query_id)]
    sample["question"] = [x["query"] for x in q]
    sample["reference"] = [" | ".join(x["answers"]) for x in q]
    sample["human_correct"] = ""
    sample[KEY].to_csv(key_path, index=False)  # no rater opens it
    sample[SHEET].to_csv(sheet_path, index=False)
    return sheet_path


def make_rater(name: str, seed: int = config.ANALYSIS_SEED) -> Path:
    """annotation_<name>.csv: the items of annotation.csv in an order of the rater's own (§3.3)."""
    if not RATER_NAME.fullmatch(name) or name in ("key", AUTHOR):
        raise ValueError(f"rater name {name!r}: use letters, digits, - and _, and neither 'key' nor '{AUTHOR}'")
    d = config.labels_dir()
    path = d / f"annotation_{name}.csv"
    if path.exists():
        raise FileExistsError(f"{path} exists and may hold labels; delete it deliberately to redo it")
    sheet = pd.read_csv(d / "annotation.csv")
    sheet = sheet.iloc[dev_first(sheet.set, random.Random(f"{seed}:{name}"))]
    sheet["human_correct"] = ""
    sheet.to_csv(path, index=False)
    return path


def interactive(sheet: str = "annotation.csv") -> None:
    path = config.labels_dir() / sheet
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


def pairwise_kappa(wide: pd.DataFrame) -> dict[str, float]:
    """Cohen's kappa of every pair of raters (columns; rows = items) on the items both labelled."""
    out = {}
    for a, b in itertools.combinations(wide.columns, 2):
        both = wide[[a, b]].dropna()
        out[f"{a}~{b}"] = cohen_kappa(both[a], both[b]) if len(both) else float("nan")
    return out


def human_agreement(wide: pd.DataFrame) -> dict:
    """Agreement among the raters (spec amendments §3.4): Fleiss' kappa over the items every rater
    labelled, and the mean Cohen's kappa over every pair; none with a single rater."""
    if wide.shape[1] < 2:
        return {"raters": wide.shape[1], "fleiss_kappa": None, "mean_pairwise_kappa": None}
    full = wide.dropna()
    pairs = pairwise_kappa(wide)
    return {"raters": wide.shape[1], "n_items": len(full),
            "fleiss_kappa": round(fleiss_kappa(full.to_numpy()), 3) if len(full) else None,
            "mean_pairwise_kappa": round(float(np.nanmean(list(pairs.values()))), 3),
            "pairwise_kappa": {p: round(k, 3) for p, k in pairs.items()}}


def human_majority(labels: pd.DataFrame) -> pd.Series:
    """The label most raters gave on each item of a long table (item, rater, human_correct), §3.3;
    none on a tie, which an odd number of raters who all labelled the item never gives."""
    votes = labels.groupby("item").human_correct.agg(["sum", "count"])
    return (2 * votes["sum"] > votes["count"]).astype(float).where(2 * votes["sum"] != votes["count"])


def rater_labels(d: Path) -> pd.DataFrame:
    """Every labelled row of every sheet in d as one long table (item, rater, human_correct):
    annotation.csv holds the author's labels, annotation_<NAME>.csv rater NAME's (§3.5)."""
    frames = []
    for path in sorted(d.glob("annotation*.csv")):
        rater = AUTHOR if path.stem == "annotation" else path.stem.removeprefix("annotation_")
        if rater == "key":
            continue
        sheet = pd.read_csv(path)
        sheet = sheet[sheet.human_correct.notna()]
        frames.append(pd.DataFrame({"item": sheet.item, "rater": rater, "human_correct": sheet.human_correct.astype(int)}))
    return pd.concat(frames, ignore_index=True)


def kappa_ci(a: pd.Series, b: pd.Series, queries: pd.Series, n_boot: int, seed: int) -> dict:
    """Cohen's kappa of two binary columns with a query-bootstrap 95% CI: each resample draws queries
    with replacement and takes every item of a drawn query."""
    if a.empty:
        return {"n": 0, "kappa": None, "kappa_95ci": None}
    a, b = a.to_numpy(int), b.to_numpy(int)
    codes, uniques = pd.factorize(queries)  # order of first appearance: one item per query resamples the items
    k = len(uniques)
    per_query = np.stack([np.bincount(codes, w, k) for w in (np.ones_like(a), a, b, a == b)], axis=1)
    draws = np.random.default_rng(seed).integers(0, k, (n_boot, k))
    times = np.zeros((n_boot, k))
    np.add.at(times, (np.arange(n_boot)[:, None], draws), 1)
    n, ones_a, ones_b, same = (times @ per_query).T
    pa, pb = ones_a / n, ones_b / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = np.where(pe < 1, (same / n - pe) / (1 - pe), np.nan)
    if np.isnan(boots).all():  # one label throughout: kappa is undefined
        return {"n": len(a), "kappa": float("nan"), "kappa_95ci": None}
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"n": len(a), "kappa": round(cohen_kappa(a, b), 3), "kappa_95ci": [round(lo, 3), round(hi, 3)]}


def caveat(ci: list[float] | None) -> bool:
    """Spec amendments §1.3: a part carries a caveat only if its whole 95% CI lies below the floor."""
    return ci is not None and ci[1] < KAPPA_FLOOR


def outcome(panel_kappa: float, tie_break_kappa: float | None, revised: bool) -> str:
    """The outcome of judge validation (spec amendments §1.3). The tie-break judge alone is the
    fallback named in advance; after the one prompt revision only the panel is validated again."""
    if panel_kappa >= KAPPA_FLOOR:
        return "pass"
    if revised:
        return "stop for a new decision"
    if tie_break_kappa is not None and tie_break_kappa >= KAPPA_FLOOR:
        return f"{config.JUDGES[0]} alone"
    return "revise the prompt once on the dev items and validate again"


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


def current_verdicts(dataset: str, key: pd.DataFrame) -> pd.DataFrame:
    """The key with each judge's vote and the panel verdict (judge_correct) taken from the current
    judgments.jsonl: after a judge-prompt revision and re-judge (spec §7), agreement must use the
    revised verdicts, not the ones frozen into the key when the sample was drawn."""
    keys = _trial_keys(key)
    panel = panels(read_jsonl(config.dataset_dir(dataset) / "judgments.jsonl"), keys)
    out = key.copy()
    for j in config.JUDGES:
        out[verdict_column(j)] = pd.to_numeric(pd.Series([panel[k].votes[j] for k in keys], index=key.index))
    out["judge_correct"] = pd.to_numeric(pd.Series([panel[k].correct for k in keys], index=key.index))
    return out


def against_humans(x: pd.DataFrame, labels: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """§3.4 on one set of items: x is the key with each judge's vote, the panel verdict (judge_correct)
    and the human majority (human_correct); labels holds every rater's label on those items."""
    raters = sorted(labels.rater.unique())
    wide = labels.pivot(index="item", columns="rater", values="human_correct")
    x = x.join(wide.add_prefix("rater_"), on="item")

    def kappa(part: pd.DataFrame, judge: str = "judge_correct", human: str = "human_correct") -> dict:
        part = part[part[human].notna() & part[judge].notna()]
        return kappa_ci(part[human], part[judge], part.dataset + "/" + part.query_id, n_boot, seed)

    def by(column: str) -> dict:
        return {v: {**(k := kappa(part)), "caveat": caveat(k["kappa_95ci"])} for v, part in x.groupby(column)}

    h, j = x.human_correct.astype(int), x.judge_correct.astype(int)
    x = x.assign(kind=x.condition.where(x.condition.isin(["no_context", "oracle"]), "retriever"))
    panel = kappa(x)
    with_rater = {r: kappa(x, human=f"rater_{r}") for r in raters}
    return {**panel,
            "percent_agreement": round(float(np.mean(h == j)), 3),
            "confusion(human x judge)": pd.crosstab(h, j).to_dict(),
            "passes_floor_0.667": panel["kappa"] >= KAPPA_FLOOR,
            "by_condition_agreement": x.assign(agree=h == j).groupby("condition").agree.mean().round(2).to_dict(),
            "kappa_by_judge": {judge: kappa(x, verdict_column(judge)) for judge in config.JUDGES},
            "human_agreement": human_agreement(wide),
            "panel_with_each_rater": {"mean_kappa": round(float(np.mean([k["kappa"] for k in with_rater.values()])), 3),
                                      "by_rater": with_rater},
            "kappa_author_alone": with_rater.get(AUTHOR),
            "by_generator": by("generator"),
            "by_dataset": by("dataset"),
            "by_kind": by("kind"),  # No-Context, Oracle, retriever trials; a No-Context caveat reaches the headroom
            "confusion_by_generator": {g: pd.crosstab(h[part.index], j[part.index]).to_dict()
                                       for g, part in x.groupby("generator")}}


def agreement(ds: Dataset | None = None, n_boot: int = 5000, seed: int = 0, revised: bool = False) -> dict:
    """The judge-validation report of spec amendments §3.4 and its §1.3 outcome, on the label sample
    in labels_dir() or, given a dataset, on the trial run's sample in that dataset's directory.
    `revised`: the verdicts come from the one revision of the judge prompt (§1.3)."""
    d = config.labels_dir() if ds is None else config.dataset_dir(ds.name)
    key = pd.read_csv(d / "annotation_key.csv")
    if "dataset" not in key:  # the trial run drew a sample per dataset
        key["dataset"] = ds.name
    if "generator" not in key:  # ... the pilot's before the generator was in the key (§0)
        key["generator"] = config.LEGACY_GENERATOR
    names = list(key.dataset.unique())
    key = pd.concat([current_verdicts(name, part) for name, part in key.groupby("dataset", sort=False)]).sort_index()
    labels = rater_labels(d)
    m = key.join(human_majority(labels).rename("human_correct"), on="item")
    out: dict[str, Any] = {"raters": sorted(labels.rater.unique())}
    for s in ("dev", "val"):
        x = m[(m.set == s) & m.human_correct.notna() & m.judge_correct.notna()]
        if not x.empty:
            out[s] = against_humans(x, labels[labels.item.isin(x.item)], n_boot, seed)
    if "val" in out:
        out["outcome"] = outcome(out["val"]["kappa"], out["val"]["kappa_by_judge"][config.JUDGES[0]]["kappa"], revised)
    votes = []
    for name in names:
        judgments = list(read_jsonl(config.dataset_dir(name) / "judgments.jsonl"))
        votes += [p.votes for p in panels(judgments, {trial_key(r) for r in judgments}).values()]
    out["among_judges"] = judge_agreement(pd.DataFrame(votes, columns=list(config.JUDGES)))
    retests = {(name, *trial_key(r)): r["correct"]
               for name in names for r in read_jsonl(config.dataset_dir(name) / "retest.jsonl")}
    if retests:
        tie_break = key[verdict_column(config.JUDGES[0])]  # the retest re-asks the tie-break judge
        trials = [(name, *t) for name, t in zip(key.dataset, _trial_keys(key))]
        pairs = [(s, retests[t] == v) for s, t, v in zip(key.set, trials, tie_break) if t in retests]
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
