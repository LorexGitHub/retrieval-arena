"""Command line: python -m arena <command> --dataset repliqa|mirage

Order of a full run (one dataset):
  check → corpus → check-models (on the HPC, spec amendments §9 step 2) → retrieve → generate → judge → similarity → score
  → stopping-rule (RepLiQA, spec amendments §4.3) → geometry → hybrid (descriptive, outside the plan)
  → annotate --make (once both datasets have generated the exploration queries) → annotate → retest → agreement
  (agreement without --dataset: the label sample of both datasets, spec amendments §3.4)
Every command resumes where it stopped. Run `smoke` first on a new machine.
generate, judge and similarity take `--set exploration | confirmation` (spec amendments §7.1); retrieve
and score always cover every query, and trials.parquet carries the `exploration` flag.
No confirmation query is judged or scored before the tag prereg-analysis (arena/prereg.py).
generate runs every generator and judge every judge of config.py, or the one `--generator` /
`--judge` names (spec amendments §0).
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import sys
import time

from . import config, practice, prereg


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _models(arg: str | None):
    return config.roster(arg.split(",") if arg else None)


def cmd_check(a):
    ok = True
    for pkg in ("numpy", "pandas", "pyarrow", "scipy", "bm25s", "PyStemmer", "datasets", "sentence-transformers",
                "torch", "transformers", "einops"):
        try:
            log(f"{pkg:22s} {md.version(pkg)}")
        except md.PackageNotFoundError:
            log(f"{pkg:22s} MISSING")
            ok = False
    if a.embeddings:
        ok &= _check_embeddings(_models(a.models))
    if a.no_ollama:
        log("check passed" if ok else "check found problems (see above)")
        return 0 if ok else 1
    from .llm import LLMError, OllamaLLM, check_families
    try:
        check_families(config.GENERATORS, config.JUDGES)
        log("families: every judge apart from every generator and every other judge")
    except LLMError as e:
        log(str(e))
        ok = False
    for m in (*config.GENERATORS, *config.JUDGES):
        llm = OllamaLLM(m, log=log)
        try:
            llm.ping()
            dg = llm.digest()
            log(f"ollama {m:20s} {'digest ' + dg[:12] if dg else 'NOT PULLED -> ollama pull ' + m}")
            ok &= dg is not None
        except LLMError as e:
            log(str(e))
            ok = False
    log("check passed" if ok else "check found problems (see above)")
    return 0 if ok else 1


def _check_embeddings(specs, probes: list[str] | None = None) -> bool:
    """Board step 6: every embedding model loads at its pin and encodes; one line per model. Then no two
    of the checked models may be one model under two names (geometry.duplicates on `probes`)."""
    import gc

    from . import retrieve
    from .geometry import duplicates, probe_texts
    probes = probe_texts() if probes is None else probes
    ok, probe = True, []
    for spec in specs:
        r = retrieve.load_and_encode(spec, probes=probes)
        gc.collect()
        if r["ok"]:
            log(f"embedding {spec.key:36s} block {spec.block}  max_seq_length {r['max_seq_length'] or 'none':>4}  "
                f"dim {r['dimension']:5d}  {r['seconds_per_chunk']:.3f} s/chunk  OK")
            probe.append((spec, r["probe_vectors"]))
        else:
            log(f"embedding {spec.key:36s} block {spec.block}  FAILED: {r['error']}")
            ok = False
    for a, b, cka in duplicates(probe):
        log(f"DUPLICATE: {a} and {b} have linear CKA {cka:.4f} on {len(probes)} RepLiQA windows; "
            "replace one by the next draw in its cell (spec amendments §4.1)")
        ok = False
    return ok


def cmd_check_models(a):
    from . import datasets, manifest, model_check
    report = model_check.run(datasets.load(a.dataset), _llm, log=log)
    path = config.dataset_dir(a.dataset) / "model_check.json"
    path.write_text(json.dumps(report, indent=1))
    digests = {r["model"]: r["digest"] for r in report}
    log("wrote", path, "and", manifest.write(a.dataset, digests.get))
    ok = model_check.passed(report)
    log("every model accepted the request, returned no reasoning and has a digest" if ok
        else "check-models found problems (see above)")
    return 0 if ok else 1


def cmd_corpus(a):
    from . import datasets
    ds = datasets.load_hf(a.dataset)
    info = datasets.save(ds, datasets.first_sample(a.dataset))
    (config.dataset_dir(a.dataset) / "corpus_info.json").write_text(json.dumps(info, indent=1))
    log(json.dumps(info, indent=1))


def cmd_retrieve(a):
    from . import datasets, retrieve
    ds = datasets.load(a.dataset)
    if not a.skip_bm25:
        retrieve.run_bm25(ds, log=log)
    if a.bm25_only:
        return
    failed = []
    for spec in _models(a.models):
        try:
            retrieve.run_embedding(ds, spec, log=log)
        except Exception as e:  # one broken model must not stop the others
            failed.append(spec.key)
            log(f"FAILED {spec.key}: {type(e).__name__}: {e}")
            if spec.key in config.FALLBACKS:
                fb = config.FALLBACKS[spec.key]
                log(f"-> spec fallback: run `python -m arena retrieve --dataset {a.dataset} --models {fb.key} --skip-bm25`")
    if failed:
        log(f"retrieve failed for {', '.join(failed)}")
        return 1


def _llm(model):
    from .llm import OllamaLLM, check_families
    check_families(config.GENERATORS, config.JUDGES)
    llm = OllamaLLM(model, log=log)
    llm.ping()
    return llm


def cmd_generate(a):
    from . import datasets, generate
    ds = datasets.load(a.dataset, a.query_set)
    conditions = a.conditions.split(",") if a.conditions else None
    for g in [a.generator] if a.generator else config.GENERATORS:
        generate.run(ds, _llm(g), conditions, a.limit, log=log)


def cmd_judge(a):
    from . import datasets, judge
    ds = datasets.load(a.dataset, a.query_set)
    if not all(q["exploration"] for q in ds.queries):  # a verdict already reveals correctness
        prereg.require_frozen()
    for j in [a.judge] if a.judge else config.JUDGES:
        judge.run(ds, _llm(j), secondary=not a.no_secondary, limit=a.limit, log=log)


def cmd_similarity(a):
    from . import datasets, score
    score.run_similarity(datasets.load(a.dataset, a.query_set), log=log)


def cmd_score(a):
    from . import datasets, score
    from .io import read_jsonl
    ds = datasets.load(a.dataset)
    confirmation = {q["qid"] for q in ds.queries if not q["exploration"]}
    if any(r["qid"] in confirmation for r in read_jsonl(config.dataset_dir(a.dataset) / "judgments.jsonl")):
        prereg.require_frozen()
    score.write_trials(ds, log=log)
    cmd_manifest(a)


def cmd_hybrid(a):
    from . import datasets, hybrid
    df = hybrid.table(datasets.load(a.dataset, a.query_set))
    out = config.dataset_dir(a.dataset) / "hybrid.csv"
    df.to_csv(out, index=False)
    cols = ["model", "bm25_hit@5", "dense_hit@5", "hybrid_hit@5", "gain@5"]
    log(f"\n{df[cols].sort_values('dense_hit@5').round(3).to_string(index=False)}\nwritten to {out}")


def cmd_geometry(a):
    from . import datasets, geometry
    log("wrote", geometry.run(datasets.load(a.dataset), log=log))


def cmd_annotate(a):
    from . import annotate
    if a.make:
        log("wrote", annotate.make_sample())
    elif a.make_rater:
        log("wrote", annotate.make_rater(a.make_rater))
    else:
        annotate.interactive(a.sheet)


def cmd_retest(a):
    from . import annotate, datasets
    ds, llm = datasets.load(a.dataset), _llm(config.JUDGES[0])
    key_path = config.labels_dir() / "annotation_key.csv"
    log("re-judged", _retest(ds, llm, key_path) if key_path.exists() else annotate.retest(ds, llm))


def _retest(ds, llm, key_path) -> int:
    """annotate.retest on this dataset's part of the label key that `annotate --make` writes to labels/
    (practice report B5). annotate.retest is frozen analysis code and reads the trial run's key from
    <dataset>/, so the trial run still goes there."""
    import pandas as pd

    from .annotate import _trial_keys
    from .io import Appender, read_jsonl, trial_key
    from .judge import judge_one
    key = pd.read_csv(key_path)
    key = key[key.dataset == ds.name]
    d = config.dataset_dir(ds.name)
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


def _json_value(x):
    """numpy scalars as JSON booleans and numbers; str(np.bool_(False)) is "False", which reads as true."""
    return x.item() if hasattr(x, "item") else str(x)


def cmd_agreement(a):
    from . import annotate, datasets
    res = annotate.agreement(datasets.load(a.dataset) if a.dataset else None, revised=a.revised)
    text = json.dumps(res, indent=1, default=_json_value)
    print(text)
    d = config.dataset_dir(a.dataset) if a.dataset else config.labels_dir()
    (d / "judge_validation.json").write_text(text)
    log("judge validation:", res.get("outcome", "no labelled val items yet"))


def cmd_stopping_rule(a):
    """The stability check on RepLiQA (spec amendments §4.3): S0, S1, S2 and whether each block left S
    stable, written for the run notes. It decides nothing."""
    import pandas as pd

    from . import stats
    d = config.dataset_dir("repliqa")
    s = stats.stopping_rule(pd.read_parquet(d / "trials.parquet"), n_boot=a.n_boot)
    out = {"dataset": "repliqa", "stable": s.attrs["stable"], "stop_delta": stats.STOP_DELTA,
           "stop_half_width": stats.STOP_HALF_WIDTH, "n_boot": a.n_boot, "generators": s.to_dict("records")}
    (d / "stopping_rule.json").write_text(json.dumps(out, indent=1, default=_json_value))
    log(f"\n{s.round(3).to_string()}\nstable: {out['stable']} (written to {d / 'stopping_rule.json'})")


def cmd_status(a):
    from .io import read_jsonl, trial_key, verdict_key
    d = config.dataset_dir(a.dataset)
    q = sum(1 for _ in read_jsonl(d / "queries.jsonl"))
    runs = sorted(p.stem for p in (d / "runs").glob("*.jsonl")) if (d / "runs").exists() else []
    conds = len(runs) + 2
    gens = len({trial_key(r) for r in read_jsonl(d / "generations.jsonl")})
    latest = {verdict_key(r): r["status"] for r in read_jsonl(d / "judgments.jsonl")}  # a retry supersedes
    jud = sum(status == "ok" for status in latest.values())
    print(f"dataset {a.dataset}: {q} queries\nretrieval runs ({len(runs)}): {', '.join(runs)}\n"
          f"generations {gens}/{q * conds * len(config.GENERATORS)}\njudgments {jud}/{gens * len(config.JUDGES)}\n"
          f"trials.parquet: {'yes' if (d / 'trials.parquet').exists() else 'no'}")


def cmd_manifest(a):
    from . import manifest
    log("wrote", manifest.write(a.dataset))


def cmd_smoke(a):
    """End-to-end with two small embedding models, generating and judging 20 exploration queries, in data/smoke."""
    main_cache = config.CACHE_DIR  # share corpus vectors with the main run (same corpus hash)
    config.DATA_DIR = config.ROOT / "data" / "smoke"
    config.CACHE_DIR = main_cache
    a.models, a.skip_bm25, a.bm25_only = "minilm-l6,bge-small", False, False
    a.query_set, a.conditions, a.limit, a.no_secondary, a.make = "exploration", None, 20, False, False
    a.generator, a.judge, a.embeddings, a.no_ollama = None, None, False, False
    steps = [("check", cmd_check), ("corpus", cmd_corpus), ("retrieve", cmd_retrieve), ("generate", cmd_generate),
             ("judge", cmd_judge), ("similarity", cmd_similarity), ("score", cmd_score)]
    for name, fn in steps:
        log(f"===== smoke: {name}")
        if fn(a) not in (None, 0):
            log("smoke stopped at", name)
            return 1
    import pandas as pd
    df = pd.read_parquet(config.dataset_dir(a.dataset) / "trials.parquet")
    means = df.groupby(["generator", "condition"])[["hit@5", "judge_correct", "token_recall"]].mean()
    log("\n" + means.round(3).to_string())
    log(f"smoke OK: {len(df)} trials in {config.dataset_dir(a.dataset)}")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # a Windows console's code page cannot print the help's arrows
        stream.reconfigure(errors="replace")
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--practice", action="store_true")
    is_practice = pre.parse_known_args(argv)[0].practice
    if is_practice:  # before the parser below reads config.GENERATORS and config.JUDGES
        practice.activate()
    p = argparse.ArgumentParser(prog="python -m arena", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--practice", action="store_true",
                   help="stand-in models and data/practice/ (arena/practice.py); never part of a real run")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        if name != "check":
            s.add_argument("--dataset", required=name not in ("smoke", "annotate", "agreement"), default="repliqa",
                           choices=["repliqa", "mirage"])
        return s

    def add_set(s):
        s.add_argument("--set", dest="query_set", choices=["exploration", "confirmation"],
                       help="only the exploration or only the confirmation queries (default: all)")
        return s

    s = add("check", cmd_check, "verify packages and Ollama models")
    s.add_argument("--embeddings", action="store_true",
                   help="also load every embedding model and encode 8 chunks (board step 6; downloads several GB)")
    s.add_argument("--models", help="with --embeddings: comma-separated roster keys (default: every model)")
    s.add_argument("--no-ollama", action="store_true", help="skip the generator and judge checks")
    add("check-models", cmd_check_models, "the run's request to every generator and judge at OLLAMA_URL, 20 trials")
    add("corpus", cmd_corpus, "build corpus + query sample from Hugging Face")
    s = add("retrieve", cmd_retrieve, "BM25 + embedding-model rankings (embeds corpus once per model)")
    s.add_argument("--models", help="comma-separated roster keys (default: whole roster)")
    s.add_argument("--bm25-only", action="store_true")
    s.add_argument("--skip-bm25", action="store_true")
    s = add_set(add("generate", cmd_generate, "generator answers for every trial"))
    s.add_argument("--generator", choices=config.GENERATORS, help="one generator (default: every one)")
    s.add_argument("--conditions")
    s.add_argument("--limit", type=int, help="only the first N queries (smoke tests)")
    s = add_set(add("judge", cmd_judge, "judge verdicts (+ secondary metrics on the subsample)"))
    s.add_argument("--judge", choices=config.JUDGES, help="one judge (default: every one)")
    s.add_argument("--no-secondary", action="store_true")
    s.add_argument("--limit", type=int)
    add_set(add("similarity", cmd_similarity, "semantic similarity answer vs reference"))
    add("score", cmd_score, "write trials.parquet + manifest.json")
    add_set(add("hybrid", cmd_hybrid, "descriptive: Hit@k of BM25 fused with each embedding model by RRF "
                "(stored rankings only, outside the main question)"))
    add("geometry", cmd_geometry, "linear CKA, top-5 overlap and verdict agreement of every embedding-model pair")
    s = add("annotate", cmd_annotate, "label sample of both datasets: --make, --make-rater NAME, then label")
    s.add_argument("--make", action="store_true", help="draw the label sample from the exploration generations")
    s.add_argument("--make-rater", metavar="NAME", help="write annotation_NAME.csv, the items in the rater's own order")
    s.add_argument("--sheet", default="annotation.csv", help="sheet to label in the terminal")
    add("retest", cmd_retest, "tie-break judge re-scores the annotated items")
    s = add("agreement", cmd_agreement, "judge validation on the label sample: Krippendorff's alpha of the panel and each judge "
            "against the human majority, agreement among raters and judges, and the outcome")
    s.set_defaults(dataset=None)  # the label sample spans both datasets; --dataset reads a trial-run sample
    s.add_argument("--revised", action="store_true", help="the verdicts come from the one revised judge prompt")
    s = sub.add_parser("stopping-rule", help="the stability check S0, S1, S2 on RepLiQA (spec amendments §4.3)")
    s.set_defaults(fn=cmd_stopping_rule)
    s.add_argument("--n-boot", type=int, default=2000, help="bootstrap draws (default: the notebook's 2,000)")
    add("status", cmd_status, "progress of a dataset")
    add("manifest", cmd_manifest, "write manifest.json")
    s = add("smoke", cmd_smoke, "20-query end-to-end test in data/smoke")
    a = p.parse_args(argv)
    try:
        practice.refuse_unless_active(is_practice)
        return a.fn(a) or 0
    except (prereg.NotFrozen, practice.PracticeData) as e:
        log(str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
