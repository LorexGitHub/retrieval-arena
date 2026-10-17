"""Command `check-models`: every generator and judge gets the run's own request before the HPC run
(spec amendments §2.2, §9 step 2). Each model answers 20 requests (10 queries under Oracle and
No-Context); the report says per model whether the request was accepted, whether reasoning text came
back although thinking is off, and the digest.
"""
from __future__ import annotations

from . import config, prompts
from .datasets import Dataset
from .generate import context_for
from .llm import LLMError, OllamaLLM

N_QUERIES = 10


def _requests(ds: Dataset, role: str):
    chunk_text = {c["id"]: c["text"] for c in ds.chunks}
    for q in ds.queries[:N_QUERIES]:
        for cond in config.ANCHORS:
            if role == "generator":
                ctx, _ = context_for(cond, q, chunk_text, runs={})
                yield prompts.generator_prompt(q["query"], ctx), {"options": config.GEN_OPTIONS}
            else:  # the judge grades the reference answer itself
                yield (prompts.judge_prompt(q["query"], q["answers"], q["answers"][0]),
                       {"options": config.JUDGE_OPTIONS, "schema": prompts.JUDGE_SCHEMA})


def run(ds: Dataset, log=print) -> list[dict]:
    report = []
    for role, models in (("generator", config.GENERATORS), ("judge", config.JUDGES)):
        for model in models:
            llm = OllamaLLM(model, retries=1, log=log)
            row = {"model": model, "role": role, "requests": 0, "accepted": True, "reasoning": False,
                   "error": None, "digest": llm.digest()}
            for (system, user), kw in _requests(ds, role):
                row["requests"] += 1
                try:
                    res = llm.chat(system, user, **kw)
                except LLMError as e:
                    row |= {"accepted": False, "error": str(e)}
                    break
                row["reasoning"] |= bool(res["reasoning"])
            log(f"{role:9s} {model:22s} accepted={row['accepted']} reasoning={row['reasoning']} "
                f"digest={(row['digest'] or 'NONE')[:19]} {row['error'] or ''}")
            report.append(row)
    return report


def passed(report) -> bool:
    return all(r["accepted"] and not r["reasoning"] and r["digest"] for r in report)
