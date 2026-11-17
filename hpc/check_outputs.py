"""Output checks of the HPC stages and tickets 17-20. Reads data/v2 through arena.config (ARENA_DATA_DIR)
and never writes. Exit 0 if every check passes, 1 otherwise; one line per check.

    python hpc/check_outputs.py corpus     --dataset repliqa
    python hpc/check_outputs.py retrieve   --dataset repliqa --keys bm25,minilm-l6
    python hpc/check_outputs.py generate   --dataset repliqa --set exploration
    python hpc/check_outputs.py judge      --dataset repliqa --set exploration [--judges a,b]
    python hpc/check_outputs.py similarity --dataset repliqa --set all
    python hpc/check_outputs.py score      --dataset repliqa
    python hpc/check_outputs.py geometry   --dataset repliqa
    python hpc/check_outputs.py ticket     --ticket 17 | 18 | 19 | 20
    python hpc/check_outputs.py main-judges        (prints the judges ticket 19 runs, from ticket 18's outcome)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arena import config  # noqa: E402
from arena.io import read_jsonl, trial_key, verdict_key  # noqa: E402
from arena.judge import settled  # noqa: E402

DATASETS = ("repliqa", "mirage")
FAILED: list[str] = []


def report(ok: bool, what: str) -> bool:
    print(f"{'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        FAILED.append(what)
    return ok


def ddir(dataset: str) -> Path:
    return config.DATA_DIR / dataset


def queries(dataset: str, query_set: str = "all") -> list[dict]:
    qs = list(read_jsonl(ddir(dataset) / "queries.jsonl"))
    if query_set == "all":
        return qs
    return [q for q in qs if q["exploration"] is (query_set == "exploration")]


def expected_keys(dataset: str) -> list[str]:
    """bm25 and every roster key, blocks 1 and 2 included; a fallback stands in for its model when only
    the fallback ran."""
    runs = ddir(dataset) / "runs"
    keys = []
    for spec in config.roster():
        fb = config.FALLBACKS.get(spec.key)
        if fb and not (runs / f"{spec.key}.jsonl").exists() and (runs / f"{fb.key}.jsonl").exists():
            keys.append(fb.key)
        else:
            keys.append(spec.key)
    return [config.BM25_KEY, *keys]


def conditions(dataset: str) -> list[str]:
    runs = ddir(dataset) / "runs"
    return [*config.ANCHORS, *sorted(p.stem for p in runs.glob("*.jsonl"))] if runs.exists() else list(config.ANCHORS)


def latest(path: Path, key) -> dict:
    out = {}
    for r in read_jsonl(path):
        out[key(r)] = r
    return out


# ---------------------------------------------------------------- stage checks

def check_corpus(dataset: str) -> None:
    qs = queries(dataset)
    report(len(qs) == config.N_QUERIES, f"{dataset}: {len(qs)} queries, expected {config.N_QUERIES}")
    n_exp = sum(q["exploration"] for q in qs)
    report(n_exp == config.N_EXPLORATION, f"{dataset}: {n_exp} exploration queries, expected {config.N_EXPLORATION}")
    missing = [q["qid"] for q in qs if not all(q.get(f) for f in ("gold", "gold_annotated", "gold_t06"))]
    report(not missing, f"{dataset}: every query carries gold, gold_annotated and gold_t06 ({len(missing)} without)")
    n_chunks = sum(1 for _ in read_jsonl(ddir(dataset) / "corpus.jsonl"))
    report(n_chunks > 0, f"{dataset}: corpus.jsonl has {n_chunks} chunks")


def check_retrieve(dataset: str, keys: list[str]) -> None:
    qids = {q["qid"] for q in queries(dataset)}
    specs = {s.key: s for s in config.roster() + list(config.FALLBACKS.values())}
    # generate and judge take every run file on disk, so a leftover model would join the analysis. The
    # retrieve array checks one key per task while the other tasks write theirs, so the whole roster counts.
    extra = sorted(set(conditions(dataset)) - set(keys) - set(expected_keys(dataset)) - set(config.ANCHORS))
    report(not extra, f"{dataset}: no run outside the roster in runs/ (found: {', '.join(extra) or 'none'})")
    for key in keys:
        run = ddir(dataset) / "runs" / f"{key}.jsonl"
        ranked = {r["qid"] for r in read_jsonl(run) if r.get("ids")}
        report(ranked >= qids, f"{dataset}/{key}: ranks {len(ranked & qids)} of {len(qids)} queries")
        meta_path = run.with_suffix(".meta.json")
        if not report(meta_path.exists(), f"{dataset}/{key}: {meta_path.name} exists") or key == config.BM25_KEY:
            continue
        meta, spec = json.loads(meta_path.read_text()), specs[key]
        length = meta.get("max_seq_length")
        report(meta.get("revision") == spec.revision, f"{dataset}/{key}: revision {meta.get('revision')} is the pin")
        report(meta.get("spec") == spec.fingerprint(length),
               f"{dataset}/{key}: fingerprint records the length the model used ({length or 'native, uncapped'})")
        expected = spec.max_len if spec.max_len else f"<= {config.MAX_SEQ_LENGTH}"
        within = length == spec.max_len if spec.max_len else (length is None or length <= config.MAX_SEQ_LENGTH)
        report(within, f"{dataset}/{key}: max_seq_length {length}, expected {expected}")


def generation_gaps(dataset: str, query_set: str) -> tuple[int, int]:
    want = {(q["qid"], c, g) for q in queries(dataset, query_set) for c in conditions(dataset)
            for g in config.GENERATORS}
    have = {trial_key(r) for r in read_jsonl(ddir(dataset) / "generations.jsonl")}
    return len(want), len(want - have)


def check_generate(dataset: str, query_set: str) -> None:
    n_cond = len(conditions(dataset))
    report(n_cond == len(expected_keys(dataset)) + len(config.ANCHORS),
           f"{dataset}: {n_cond} conditions (2 anchors + {n_cond - 2} retrieval runs), "
           f"expected {len(expected_keys(dataset)) + len(config.ANCHORS)}")
    want, missing = generation_gaps(dataset, query_set)
    report(missing == 0, f"{dataset}/{query_set}: {want - missing} of {want} generations, {missing} missing")


def check_judge(dataset: str, query_set: str, judges: list[str]) -> None:
    explore = {q["qid"]: q["exploration"] for q in queries(dataset, query_set)}
    gens = {trial_key(r) for r in read_jsonl(ddir(dataset) / "generations.jsonl") if r["qid"] in explore}
    rows = list(read_jsonl(ddir(dataset) / "judgments.jsonl"))
    asked = Counter(verdict_key(r) for r in rows)
    last = {verdict_key(r): r.get("status") for r in rows}
    latest = {verdict_key(r): r for r in rows}
    for j in judges:
        want = gens
        if len(judges) > 2 and j == config.JUDGES[-1]:  # as judge.run: every exploration trial, else where needed
            want = {t for t in gens if explore[t[0]] or not settled({k: latest.get((*t, k)) for k in config.JUDGES})}
        missing = sum((*t, j) not in last for t in want)
        awaiting = sum(last.get((*t, j)) not in (None, "ok") and asked[(*t, j)] < 2 for t in gens)
        unreadable = sum(last.get((*t, j)) not in (None, "ok") and asked[(*t, j)] >= 2 for t in gens)
        report(missing == 0, f"{dataset}/{query_set}/{j}: {len(want) - missing} of {len(want)} generations judged")
        report(awaiting == 0, f"{dataset}/{query_set}/{j}: {awaiting} parse_error awaiting the retry")
        print(f"     {dataset}/{query_set}/{j}: {unreadable} verdicts unreadable after the retry (count toward "
              f"no_panel_verdict)")


def check_similarity(dataset: str, query_set: str) -> None:
    keep = {q["qid"] for q in queries(dataset, query_set)}
    gens = {trial_key(r) for r in read_jsonl(ddir(dataset) / "generations.jsonl") if r["qid"] in keep}
    have = {trial_key(r) for r in read_jsonl(ddir(dataset) / "similarity.jsonl")}
    report(gens <= have, f"{dataset}/{query_set}: similarity for {len(gens & have)} of {len(gens)} generations")


def check_manifest(dataset: str) -> None:
    path = ddir(dataset) / "manifest.json"
    if not report(path.exists(), f"{dataset}: manifest.json exists"):
        return
    m = json.loads(path.read_text())
    digests = {**m["generators"]["digests"], **m["judges"]["digests"]}
    absent = [k for k, v in digests.items() if not v]
    report(not absent, f"{dataset}: manifest has a digest for all {len(digests)} Ollama models"
                       + (f" (none for {', '.join(absent)})" if absent else ""))
    runs = set(m.get("retrieval_runs", {}))
    report(runs >= set(expected_keys(dataset)), f"{dataset}: manifest lists {len(runs)} retrieval runs with metadata")


def check_score(dataset: str) -> None:
    import pandas as pd
    path = ddir(dataset) / "trials.parquet"
    if not report(path.exists(), f"{dataset}: trials.parquet exists"):
        return
    df = pd.read_parquet(path)
    per = df.groupby(["query_id", "condition"]).size()
    n_gen = len(config.GENERATORS)
    report(bool((per == n_gen).all()), f"{dataset}: {n_gen} rows per (query, condition) in {len(per)} pairs "
                                        f"({int((per != n_gen).sum())} pairs differ)")
    print(f"     {dataset}: {len(df)} trials, blocks {sorted(df['block'].unique().tolist())}")
    check_manifest(dataset)


def check_geometry(dataset: str) -> None:
    path = ddir(dataset) / "geometry.json"
    report(path.exists() and path.stat().st_size > 2, f"{dataset}: geometry.json written")


# ---------------------------------------------------------------- ticket checks

def main_judges() -> list[str]:
    """The judges of the main run, from the agreement outcome of ticket 18 (spec amendments §1.3)."""
    path = config.DATA_DIR / "labels" / "judge_validation.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `python -m arena agreement` once every rater has finished")
    outcome = json.loads(path.read_text()).get("outcome", "")
    if outcome == "pass":
        return list(config.JUDGES)
    if outcome == f"{config.JUDGES[0]} alone":
        return [config.JUDGES[0]]
    raise SystemExit(f"the agreement outcome is {outcome!r}; the main run waits (spec amendments §1.3)")


def ticket_17() -> None:
    for d in DATASETS:
        check_retrieve(d, expected_keys(d))
        check_generate(d, "exploration")
        want, missing = generation_gaps(d, "exploration")
        # every block enters every analysis (ticket 22): the roster, bm25 and the anchors
        conditions = len(config.roster()) + 1 + len(config.ANCHORS)
        expected = config.N_EXPLORATION * conditions * len(config.GENERATORS)
        report(want == expected, f"{d}: exploration target is {want} generations, expected "
               f"{config.N_EXPLORATION} x {conditions} x {len(config.GENERATORS)} = {expected:,}")
        check_manifest(d)
        n = sum(1 for _ in read_jsonl(ddir(d) / "judgments.jsonl"))
        report(n == 0, f"{d}: no verdicts yet ({n} found)")


def ticket_18() -> None:
    for d in DATASETS:
        check_judge(d, "exploration", list(config.JUDGES))
    retest = sum(1 for d in DATASETS for _ in read_jsonl(ddir(d) / "retest.jsonl"))
    report(retest > 0, f"retest: {retest} re-judged items")
    labels = config.DATA_DIR / "labels"
    sheets = sorted(p.name for p in labels.glob("annotation*.csv") if p.name != "annotation_key.csv")
    print(f"     rater sheets: {', '.join(sheets) or 'none'}")
    jv = labels / "judge_validation.json"
    if report(jv.exists(), "agreement has run (labels/judge_validation.json)"):
        print(f"     outcome: {json.loads(jv.read_text()).get('outcome')}")


def ticket_19() -> None:
    judges = main_judges()
    for d in DATASETS:
        check_generate(d, "all")
        check_judge(d, "all", judges)
        check_similarity(d, "all")
        check_score(d)
        trials = ddir(d) / "trials.parquet"
        tagged = subprocess.run(["git", "log", "-1", "--format=%ct", "prereg-analysis"], cwd=config.ROOT,
                                capture_output=True, text=True).stdout.strip()
        if trials.exists() and tagged:
            report(trials.stat().st_mtime > int(tagged), f"{d}: trials.parquet written after the prereg-analysis tag")


def ticket_20() -> None:
    path = config.DATA_DIR / "repliqa" / "stopping_rule.json"
    if report(path.exists(), "stability check computed (repliqa/stopping_rule.json)"):
        print(f"     stable: {json.loads(path.read_text())['stable']}")
    for d in DATASETS:
        check_geometry(d)
    for d in DATASETS:
        for g in config.GENERATORS:
            nb = config.DATA_DIR / "notebooks" / f"analysis_v2.{d}.{g.replace(':', '_')}.ipynb"
            report(nb.exists(), f"the notebook ran end to end for {d} and {g}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", choices=["corpus", "retrieve", "generate", "judge", "similarity", "score", "geometry",
                                     "ticket", "main-judges"])
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--set", dest="query_set", default="all", choices=["exploration", "confirmation", "all"])
    p.add_argument("--keys")
    p.add_argument("--judges")
    p.add_argument("--ticket", choices=["17", "18", "19", "20"])
    a = p.parse_args(argv)
    if a.check == "main-judges":
        print(",".join(main_judges()))
        return 0
    if a.check == "ticket":
        {"17": ticket_17, "18": ticket_18, "19": ticket_19, "20": ticket_20}[a.ticket]()
    elif a.check == "retrieve":
        check_retrieve(a.dataset, a.keys.split(",") if a.keys else expected_keys(a.dataset))
    elif a.check == "judge":
        check_judge(a.dataset, a.query_set, a.judges.split(",") if a.judges else list(config.JUDGES))
    elif a.check in ("generate", "similarity"):
        {"generate": check_generate, "similarity": check_similarity}[a.check](a.dataset, a.query_set)
    else:
        {"corpus": check_corpus, "score": check_score, "geometry": check_geometry}[a.check](a.dataset)
    print(f"{len(FAILED)} check(s) failed" if FAILED else "every check passed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
