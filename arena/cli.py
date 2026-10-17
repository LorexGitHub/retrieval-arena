"""Command line: python -m arena <command> --dataset repliqa|mirage

Order of a full run (one dataset):
  check → corpus → relabel → retrieve → generate → judge → similarity → score
  → annotate --make → annotate → retest → agreement
Every command resumes where it stopped. Run `smoke` first on a new machine.
generate, judge and similarity take `--set exploration | confirmation` (spec amendments §7.1); retrieve
and score always cover every query, and trials.parquet carries the `exploration` flag.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import sys
import time

from . import config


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
    from .llm import LLMError, OllamaLLM, check_families
    try:
        check_families(config.GENERATORS, config.JUDGES)
        log("generators and judges: every judge has a family of its own")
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


def cmd_check_models(a):
    from . import datasets, manifest, model_check
    from .llm import check_families
    check_families(config.GENERATORS, config.JUDGES)
    report = model_check.run(datasets.load(a.dataset), log=log)
    (config.dataset_dir(a.dataset) / "model_check.json").write_text(json.dumps(report, indent=1))
    log("wrote", manifest.write(a.dataset))
    ok = model_check.passed(report)
    log("every model accepted the request, returned no reasoning and has a digest" if ok else "check-models FAILED")
    return 0 if ok else 1


def cmd_corpus(a):
    from . import datasets
    ds = datasets.load_hf(a.dataset)
    info = datasets.save(ds, datasets.first_sample(a.dataset))
    (config.dataset_dir(a.dataset) / "corpus_info.json").write_text(json.dumps(info, indent=1))
    log(json.dumps(info, indent=1))


def cmd_relabel(a):
    from . import relabel
    log(json.dumps(relabel.run(a.dataset), indent=1))


def cmd_retrieve(a):
    from . import datasets, retrieve
    ds = datasets.load(a.dataset)
    if not a.skip_bm25:
        retrieve.run_bm25(ds, log=log)
    if a.bm25_only:
        return
    for spec in _models(a.models):
        try:
            retrieve.run_embedding(ds, spec, log=log)
        except Exception as e:  # one broken model must not stop the others
            log(f"FAILED {spec.key}: {type(e).__name__}: {e}")
            if spec.key in config.FALLBACKS:
                fb = config.FALLBACKS[spec.key]
                log(f"-> spec fallback: run `python -m arena retrieve --dataset {a.dataset} --models {fb.key} --skip-bm25`")


def _llm(model):
    from .llm import OllamaLLM, check_families
    check_families(config.GENERATORS, config.JUDGES)
    llm = OllamaLLM(model, log=log)
    llm.ping()
    return llm


def cmd_generate(a):
    from . import datasets, generate
    ds = datasets.load(a.dataset, a.query_set)
    for g in [a.generator] if a.generator else config.GENERATORS:
        generate.run(ds, _llm(g), a.conditions.split(",") if a.conditions else None, a.limit, log=log)


def cmd_judge(a):
    from . import datasets, judge
    ds = datasets.load(a.dataset, a.query_set)
    for j in [a.judge] if a.judge else config.JUDGES:
        # the secondary metrics come from the tie-break judge alone
        judge.run(ds, _llm(j), secondary=not a.no_secondary and j == config.JUDGES[0], limit=a.limit, log=log)


def cmd_similarity(a):
    from . import datasets, score
    score.run_similarity(datasets.load(a.dataset, a.query_set), log=log)


def cmd_score(a):
    from . import datasets, score
    ds = datasets.load(a.dataset)
    score.write_trials(ds, log=log)
    cmd_manifest(a)


def cmd_annotate(a):
    from . import annotate, datasets
    ds = datasets.load(a.dataset)
    if a.make:
        log("wrote", annotate.make(ds))
    else:
        annotate.interactive(ds)


def cmd_retest(a):
    from . import annotate, datasets
    log("re-judged", annotate.retest(datasets.load(a.dataset), _llm(config.JUDGES[0])))


def cmd_agreement(a):
    from . import annotate, datasets
    res = annotate.agreement(datasets.load(a.dataset))
    print(json.dumps(res, indent=1, default=str))
    (config.dataset_dir(a.dataset) / "judge_validation.json").write_text(json.dumps(res, indent=1, default=str))


def cmd_status(a):
    from .io import read_jsonl
    d = config.dataset_dir(a.dataset)
    q = sum(1 for _ in read_jsonl(d / "queries.jsonl"))
    runs = sorted(p.stem for p in (d / "runs").glob("*.jsonl")) if (d / "runs").exists() else []
    conds = len(runs) + 2
    gens = sum(1 for _ in read_jsonl(d / "generations.jsonl"))
    jud = sum(1 for _ in read_jsonl(d / "judgments.jsonl"))
    print(f"dataset {a.dataset}: {q} queries\nretrieval runs ({len(runs)}): {', '.join(runs)}\n"
          f"generations {gens}/{q * conds * len(config.GENERATORS)}\njudgments {jud}/{gens * len(config.JUDGES)}\n"
          f"trials.parquet: {'yes' if (d / 'trials.parquet').exists() else 'no'}")


def cmd_manifest(a):
    from . import manifest
    log("wrote", manifest.write(a.dataset))


def cmd_smoke(a):
    """End-to-end with two small embedding models, generating and judging 20 queries, in data/v2-smoke."""
    main_cache = config.CACHE_DIR  # share corpus vectors with the main run (same corpus hash)
    config.DATA_DIR = config.ROOT / "data" / "v2-smoke"
    config.CACHE_DIR = main_cache
    a.models, a.skip_bm25, a.bm25_only = "minilm-l6,bge-small", False, False
    a.query_set, a.conditions, a.limit, a.no_secondary, a.make = None, None, 20, False, False
    a.generator, a.judge = None, None
    steps = [("check", cmd_check), ("corpus", cmd_corpus), ("relabel", cmd_relabel), ("retrieve", cmd_retrieve),
             ("generate", cmd_generate), ("judge", cmd_judge), ("similarity", cmd_similarity), ("score", cmd_score)]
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
    p = argparse.ArgumentParser(prog="python -m arena", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        if name != "check":
            s.add_argument("--dataset", required=name != "smoke", default="repliqa", choices=["repliqa", "mirage"])
        return s

    def add_set(s):
        s.add_argument("--set", dest="query_set", choices=["exploration", "confirmation"],
                       help="only the exploration or only the confirmation queries (default: all)")
        return s

    add("check", cmd_check, "verify packages and Ollama models")
    add("check-models", cmd_check_models, "20 requests per generator and judge at OLLAMA_URL (before the HPC run)")
    add("corpus", cmd_corpus, "build corpus + query sample from Hugging Face")
    add("relabel", cmd_relabel, "gold chunks by answer containment (before generate)")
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
    s = add("annotate", cmd_annotate, "judge-validation sample: --make, then label")
    s.add_argument("--make", action="store_true")
    add("retest", cmd_retest, "judge re-scores the annotated items")
    add("agreement", cmd_agreement, "Cohen's kappa judge vs human")
    add("status", cmd_status, "progress of a dataset")
    add("manifest", cmd_manifest, "write manifest.json")
    s = add("smoke", cmd_smoke, "20-query end-to-end test in data/v2-smoke")
    a = p.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
