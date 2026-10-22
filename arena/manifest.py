"""manifest.json per dataset (spec §10): package versions, embedding model ids (from the
retrieval-run metadata), Ollama model digests, prompts, seeds, k and the BM25 parameters."""
from __future__ import annotations

import importlib.metadata as md
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from collections.abc import Callable

from . import config, prompts

PACKAGES = ("numpy", "pandas", "scipy", "bm25s", "PyStemmer", "sentence-transformers", "torch", "transformers",
            "datasets")


def _version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def ollama_digest(model: str) -> str | None:
    from .llm import OllamaLLM
    return OllamaLLM(model).digest()


def build(dataset: str, digest: Callable[[str], str | None] = ollama_digest) -> dict:
    runs = config.dataset_dir(dataset) / "runs"
    metas = {p.name.removesuffix(".meta.json"): json.loads(p.read_text())
             for p in sorted(runs.glob("*.meta.json"))} if runs.exists() else {}
    return {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": dataset,
        "python": sys.version, "platform": platform.platform(),
        "packages": {p: _version(p) for p in PACKAGES},
        "k": config.K, "cutoffs": list(config.CUTOFFS), "top_n": config.TOP_N,
        "n_queries": config.N_QUERIES, "chunk_words": config.CHUNK_WORDS, "n_exploration": config.N_EXPLORATION,
        "secondary_every": config.SECONDARY_EVERY, "bm25": config.BM25,
        "seeds": {"query_sample": config.SAMPLE_SEED, "generator": config.GEN_OPTIONS["seed"],
                  "judge": config.JUDGE_OPTIONS["seed"], "annotation": config.ANNOTATION_SEED,
                  "analysis_bootstrap": config.ANALYSIS_SEED, "query_sample_second_draw": config.SECOND_DRAW_SEED},
        "generators": {"options": config.GEN_OPTIONS, "digests": {g: digest(g) for g in config.GENERATORS}},
        "judges": {"options": config.JUDGE_OPTIONS, "tie_break": config.JUDGES[0],
                   "digests": {j: digest(j) for j in config.JUDGES}},
        "prompts": {"generator_context": prompts.GEN_SYSTEM_CONTEXT,
                    "generator_no_context": prompts.GEN_SYSTEM_NO_CONTEXT,
                    "judge": prompts.JUDGE_SYSTEM, "secondary": prompts.SECONDARY_SYSTEM,
                    "hashes": prompts.PROMPT_HASHES},
        "datasets": {name: asdict(src) for name, src in config.DATASETS.items()},
        "similarity_model": {"hf_id": config.SIMILARITY_MODEL, "revision": config.SIMILARITY_REVISION},
        "embedding_roster": {s.key: {"revision": s.revision, "code_revision": s.code_revision,
                                     "fingerprint": s.fingerprint(s.max_len), "block": s.block,
                                     "family": s.family, "n_parameters": s.n_parameters, "dtype": s.dtype}
                             for s in [*config.roster(), *config.FALLBACKS.values()]},
        "retrieval_runs": metas,
    }


def write(dataset: str, digest: Callable[[str], str | None] = ollama_digest) -> Path:
    """A model Ollama cannot name now (e.g. `score` on a node without `ollama serve`) keeps the digest
    the manifest already holds."""
    path = config.dataset_dir(dataset) / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    known = {**old.get("generators", {}).get("digests", {}), **old.get("judges", {}).get("digests", {})}
    path.write_text(json.dumps(build(dataset, lambda m: digest(m) or known.get(m)), indent=1, default=str))
    return path
