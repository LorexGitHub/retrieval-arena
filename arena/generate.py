"""Stage `generate`: one answer per trial (query × condition × generator), spec §4, §5 and amendments §0.

Writes data/main/<dataset>/generations.jsonl, appended per trial, resumable.
"""
from __future__ import annotations

from . import config, prompts
from .config import condition_kind
from .datasets import Dataset
from .io import Appender, read_jsonl, trial_key
from .llm import LLM
from .retrieve import load_runs


def conditions_for(dataset: str, only: list[str] | None = None) -> list[str]:
    """Anchors first, then every finished retriever condition (sorted)."""
    retrievers = sorted(load_runs(dataset))
    conds = list(config.ANCHORS) + retrievers
    if only:
        missing = [c for c in only if c not in conds]
        if missing:
            raise KeyError(f"no retrieval run for {missing}; finished: {retrievers}")
        conds = [c for c in conds if c in only]
    return conds


def context_for(condition: str, query: dict, chunk_text: dict[str, str], runs: dict) -> tuple[list[str] | None, list[str]]:
    """Returns (context texts or None, context chunk ids)."""
    if condition == "no_context":
        return None, []
    if condition == "oracle":
        ids = query["gold"][:config.K]
    else:
        ids = runs[condition][query["qid"]]["ids"][:config.K]
    return [chunk_text[i] for i in ids], ids


def ask(llm: LLM, query: str, context: list[str] | None) -> dict:
    """The generator request of every trial (spec §5, spec amendments §2.2); `check-models` sends it too."""
    system, user = prompts.generator_prompt(query, context)
    return llm.chat(system, user, options=config.GEN_OPTIONS)


def run(ds: Dataset, llm: LLM, conditions: list[str] | None = None, limit: int | None = None, log=print) -> int:
    d = config.dataset_dir(ds.name)
    out = d / "generations.jsonl"
    done = {trial_key(r) for r in read_jsonl(out)}
    runs = load_runs(ds.name)
    conds = conditions_for(ds.name, conditions)
    chunk_text = {c["id"]: c["text"] for c in ds.chunks}
    queries = ds.queries[:limit] if limit else ds.queries
    todo = [(q, c) for c in conds for q in queries if (q["qid"], c, llm.model) not in done]
    log(f"generate {ds.name} with {llm.model}: {len(todo)} trials to go, conditions {conds}")
    n = 0
    with Appender(out) as w:
        for i, (q, c) in enumerate(todo):
            ctx, ctx_ids = context_for(c, q, chunk_text, runs)
            res = ask(llm, q["query"], ctx)
            w.write({"qid": q["qid"], "condition": c, "kind": condition_kind(c), "context_ids": ctx_ids,
                     "answer": res["text"], "generator": llm.model, "prompt_hash": prompts.PROMPT_HASHES["generator"],
                     "wall_s": res["wall_s"], "prompt_tokens": res["prompt_tokens"], "output_tokens": res["output_tokens"]})
            n += 1
            if (i + 1) % 50 == 0:
                log(f"  {i + 1}/{len(todo)}")
    return n
