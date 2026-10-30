"""Draw blocks 1 and 2 of further embedding models (spec amendments §4.1, §4.2).

    python docs/research/roster-block/draw.py [--cache DIR]

Reads MTEB's model metadata at tag 2.24.14 and the results repository at commit 4961acc, both
sparse-cloned into --cache, and writes roster-block.tsv next to this file: one row per model of the
pool with its key, Hugging Face id, n_parameters, mean nDCG@10, cell, adapted_from and the reason it
was chosen or skipped.

1. Pool: open-weight, text-only, dense embedding models with a result file for each of the 10
   MTEB(eng, v2) retrieval tasks and a known n_parameters.
2. Exclusions: the roster models (block 0, its fallback and Qwen3-Embedding-4B/8B), the other sizes,
   versions and pre-training stages of a roster model's series (SERIES), and models adapted from
   either or sharing a base with a roster model.
3. Cells: terciles of mean nDCG@10 over the remaining pool × three size bands.
4. Draw: one seeded permutation of the pool, walked in order. A model is chosen if its cell is still
   empty and no chosen model shares its base (the at-most-one-per-base rule of §4.1 step 2). A model
   in load-failures.tsv, or one too large for the HPC GPU, is skipped, so the next draw in its cell
   replaces it.
5. Block 2: the same walk again over the models block 1 left, one more model per cell; no model
   shares a base with a model of either block (§4.2: "drawn the same way from the cells, without
   the models already drawn"). Block 1 is the same as when it was drawn alone.

`n_parameters` and `adapted_from` are read from the ModelMeta calls of MTEB's source with `ast`;
an arithmetic expression such as `int(7.56 * 1e6)` counts as known.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from arena import config  # noqa: E402

MTEB = ("https://github.com/embeddings-benchmark/mteb", "2.24.14")
RESULTS = ("https://github.com/embeddings-benchmark/results", "4961acce83563ada03dfbe8a7fb52fe0ce46c027")
TASKS = ("ArguAna", "CQADupstackGamingRetrieval", "CQADupstackUnixRetrieval", "ClimateFEVERHardNegatives",
         "FEVERHardNegatives", "FiQA2018", "HotpotQAHardNegatives", "SCIDOCS", "TRECCOVID", "Touche2020Retrieval.v3")
HPC_GPU_GB = 40     # a model fits if its 16-bit weights take at most this much
SERIES = {          # other sizes of a roster model's series (§4.1 step 2)
    "all-MiniLM": r"sentence-transformers/all-MiniLM-L\d+-v\d",
    "all-mpnet": r"sentence-transformers/all-mpnet-.*",
    "e5": r"intfloat/e5-(small|base|large)(-v2|-unsupervised)?",
    "gte": r"thenlper/gte-(small|base|large)",
    "bge-en": r"BAAI/bge-(small|base|large)-en(-v1\.5)?",
    "nomic-embed-text": r"nomic-ai/nomic-embed-text-v1(\.5|-unsupervised|-ablated)?",
    "Qwen3-Embedding": r"Qwen/Qwen3-Embedding-.*",
}


@dataclass(frozen=True)
class Candidate:
    name: str
    n_parameters: int
    ndcg10: float
    adapted_from: str | None = None
    revision: str | None = None


@dataclass
class Row:
    candidate: Candidate
    cell: str = ""
    block: int = 0  # 0: not drawn
    reason: str = ""

    @property
    def chosen(self) -> bool:
        return self.block > 0


def size_band(n: float) -> str:
    return "< 100M" if n < 100_000_000 else "100M-1B" if n <= 1_000_000_000 else "> 1B"


def base_of(c: Candidate, by_name: dict[str, Candidate]) -> str:
    """The end of the adapted_from chain: the model a lineage of fine-tunes started from."""
    name, seen = c.name, set()
    while name in by_name and by_name[name].adapted_from and name not in seen:
        seen.add(name)
        name = by_name[name].adapted_from
    return name


def _series(name: str) -> str | None:
    return next((series for series, pattern in SERIES.items() if re.fullmatch(pattern, name)), None)


def _exclusion(c: Candidate, roster: tuple[str, ...], by_name: dict[str, Candidate],
               roster_bases: dict[str, str]) -> str | None:
    if c.name in roster:
        return "excluded: on the roster"
    if _series(c.name):
        return f"excluded: series {_series(c.name)} of the roster"
    name, seen = c.adapted_from, set()
    while name and name not in seen:
        if name in roster:
            return f"excluded: adapted from roster model {name}"
        if _series(name):
            return f"excluded: adapted from {name}, series {_series(name)} of the roster"
        seen.add(name)
        name = by_name[name].adapted_from if name in by_name else None
    base = base_of(c, by_name)
    if base in roster_bases:
        return f"excluded: same base {base} as roster model {roster_bases[base]}"
    return None


def draw(pool: list[Candidate], roster: tuple[str, ...], unusable: dict[str, str], seed: int,
         gpu_gb: float = HPC_GPU_GB, blocks: int = 1) -> list[Row]:
    """One row per pool model, in draw order; excluded models last, by name. Each block walks the same
    order once and fills each cell once; a row's reason is that of the last walk that saw it."""
    by_name = {c.name: c for c in pool}
    rows = {c.name: Row(c) for c in pool}
    roster_bases = {base_of(by_name.get(r, Candidate(r, 0, 0)), by_name): r for r in roster}
    eligible = []
    for c in sorted(pool, key=lambda c: c.name):
        why = _exclusion(c, roster, by_name, roster_bases)
        if why:
            rows[c.name].reason = why
        else:
            eligible.append(c)
    cuts = np.quantile([c.ndcg10 for c in eligible], [1 / 3, 2 / 3])
    for c in eligible:
        rows[c.name].cell = f"T{1 + int(c.ndcg10 > cuts[0]) + int(c.ndcg10 > cuts[1])} {size_band(c.n_parameters)}"
    order = [eligible[i] for i in np.random.default_rng(seed).permutation(len(eligible))]
    bases: dict[str, str] = {}
    for block in range(1, blocks + 1):
        filled: dict[str, str] = {}
        for c in order:
            row, base = rows[c.name], base_of(c, by_name)
            if row.chosen:
                continue
            if row.cell in filled:
                row.reason = f"not reached: cell filled by {filled[row.cell]}"
            elif base in bases:
                row.reason = f"skipped: same base {base} as {bases[base]}"
            elif c.name in unusable:
                row.reason = f"skipped: {unusable[c.name]}"
            elif 2 * c.n_parameters > gpu_gb * 1e9:
                row.reason = f"skipped: 16-bit weights exceed the {gpu_gb:g} GB HPC GPU"
            else:
                row.block, row.reason = block, "chosen" if block == 1 else f"chosen for block {block}"
                filled[row.cell] = bases[base] = c.name
    return [rows[c.name] for c in order] + [rows[c.name] for c in sorted(pool, key=lambda c: c.name)
                                             if rows[c.name].reason.startswith("excluded")]


# --------------------------------------------------------------------------- sources

def _git(*args: str, cwd: Path | None = None) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True)


def fetch(cache: Path) -> tuple[Path, Path]:
    """Sparse, blobless clones of both repositories at the pinned refs; reused when present."""
    cache.mkdir(parents=True, exist_ok=True)
    clones = [(MTEB, cache / "mteb", ["/mteb/models/model_implementations/"]),
              (RESULTS, cache / "results", [f"/results/*/*/{t}.json" for t in TASKS])]
    for (url, ref), path, patterns in clones:
        if not path.exists():
            _git("clone", "-q", "--filter=blob:none", "--no-checkout", url, str(path))
        _git("sparse-checkout", "set", "--no-cone", *patterns, cwd=path)
        _git("checkout", "-q", ref, cwd=path)
    return cache / "mteb" / "mteb" / "models" / "model_implementations", cache / "results" / "results"


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.FloorDiv: operator.floordiv}


class _Unknown(Exception):
    pass


def _value(node: ast.AST, env: dict):
    """Literals, module-level constants and arithmetic on them."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_value(node.left, env), _value(node.right, env))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand, env)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_value(e, env) for e in node.elts]
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("int", "float") and len(node.args) == 1:
        return {"int": int, "float": float}[node.func.id](_value(node.args[0], env))
    raise _Unknown


def model_metas(src: Path) -> dict[str, dict]:
    """Every ModelMeta(...) call (and subclass call such as Jinav4ModelMeta) of MTEB's source, by name."""
    fields = ("name", "n_parameters", "open_weights", "modalities", "adapted_from", "model_type", "revision")
    metas: dict[str, dict] = {}
    for f in sorted(src.glob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        env: dict = {}
        for st in tree.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                try:
                    env[st.targets[0].id] = _value(st.value, env)
                except _Unknown:
                    pass
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and str(getattr(node.func, "id", "")).endswith("ModelMeta"):
                m = {}
                for kw in node.keywords:
                    if kw.arg in fields:
                        try:
                            m[kw.arg] = _value(kw.value, env)
                        except _Unknown:
                            m[kw.arg] = None
                if isinstance(m.get("name"), str):
                    metas.setdefault(m["name"], m)
    return metas


def mean_ndcg10(model_dir: Path) -> float | None:
    """Mean over the 10 tasks of each task's test nDCG@10, averaged over result revisions."""
    per_task = []
    for task in TASKS:
        vals = []
        for p in model_dir.glob(f"*/{task}.json"):
            j = json.loads(p.read_text(encoding="utf-8"))
            if "scores" in j:
                vals += [s["ndcg_at_10"] for s in j["scores"].get("test", [])]
            elif "ndcg_at_10" in j.get("test", {}):  # results written before MTEB 1.11
                vals.append(j["test"]["ndcg_at_10"])
        if not vals:
            return None
        per_task.append(np.mean(vals))
    return float(np.mean(per_task))


def roster_ids() -> tuple[str, ...]:
    specs = [*config.ROSTER, *config.SENSITIVITY.values(), *config.FALLBACKS.values(), *config.BLOCK_1_FIXED]
    return tuple(dict.fromkeys(s.hf_id for s in specs))


def read_unusable(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {r["hf_id"]: r["reason"] for r in csv.DictReader(f, delimiter="\t")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "arena-roster-block")
    a = ap.parse_args(argv)
    src, results = fetch(a.cache)
    metas = model_metas(src)
    complete = sorted(d.name.replace("__", "/", 1) for d in results.iterdir()
                      if all(any(d.glob(f"*/{t}.json")) for t in TASKS))
    open_ = [n for n in complete if metas.get(n, {}).get("open_weights") is True]
    adapted = [n for n in open_ if metas[n].get("adapted_from")]
    print(f"result files for all 10 retrieval tasks: {len(complete)}")
    print(f"  open weights: {len(open_)}, of which adapted_from set: {len(adapted)}")

    pool, dropped = [], {}
    for n in open_:
        m = metas[n]
        score = mean_ndcg10(results / n.replace("/", "__", 1))
        if m.get("modalities", ["text"]) not in (["text"], None):
            dropped[n] = "not text-only"
        elif (m.get("model_type") or ["dense"]) != ["dense"]:
            dropped[n] = "not a dense embedding model"
        elif not m.get("n_parameters"):
            dropped[n] = "n_parameters unknown"
        elif score is None:
            dropped[n] = "no test nDCG@10"
        else:
            pool.append(Candidate(n, int(m["n_parameters"]), score, m.get("adapted_from"), m.get("revision")))
    rho = spearmanr(np.log10([c.n_parameters for c in pool]), [c.ndcg10 for c in pool]).statistic
    print(f"  pool: {len(pool)}; Spearman(log size, mean nDCG@10) = {rho:.2f}")
    for why in sorted(set(dropped.values())):
        print(f"  left out, {why}: {sum(1 for v in dropped.values() if v == why)}")

    rows = draw(pool, roster_ids(), read_unusable(HERE / "load-failures.tsv"), config.ANALYSIS_SEED, blocks=2)
    print("excluded series of the roster:")
    for series in SERIES:
        names = [r.candidate.name for r in rows if r.reason == f"excluded: series {series} of the roster"]
        print(f"  {series}: {', '.join(names) or '-'}")
    with (HERE / "roster-block.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["key", "hf_id", "mteb_revision", "n_parameters", "mean_ndcg10", "cell", "adapted_from", "reason",
                    "block"])
        for r in rows:
            c = r.candidate
            w.writerow([c.name.split("/")[-1].lower() if r.chosen else "", c.name, c.revision or "",
                        c.n_parameters, f"{c.ndcg10:.4f}", r.cell, c.adapted_from or "", r.reason, r.block or ""])
    for block in (1, 2):
        print(f"block {block}, drawn:")
        for r in sorted((r for r in rows if r.block == block), key=lambda r: r.cell):
            print(f"  {r.cell:12s} {r.candidate.name:55s} {r.candidate.n_parameters / 1e6:9.0f}M {r.candidate.ndcg10:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
