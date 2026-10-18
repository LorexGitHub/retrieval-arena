"""Command `check-models` (spec amendments §2.2, §9 step 2): before the run, every generator and judge
gets the run's own request over 20 trials, the first 10 queries under Oracle and No-Context. Each
generator answers every trial and each judge grades every answer that came back, through the same
`generate.ask` and `judge.ask` as the run. Per model the report gives the requests sent, whether all
were accepted, how many replies carried reasoning text although thinking is off, and the digest.
"""
from __future__ import annotations

from collections.abc import Callable

from . import config, generate, judge
from .datasets import Dataset
from .llm import LLM, LLMError

N_QUERIES = 10  # × the two anchors: 20 trials


def _check(model: str, role: str, connect: Callable[[str], LLM], items: list, send: Callable,
           log) -> tuple[dict, list[dict]]:
    """Sends `send(llm, item)` for every item until one fails; returns the report row and the replies."""
    row = {"model": model, "role": role, "requests": 0, "accepted": False, "reasoning": 0,
           "reasoning_sample": None, "error": None, "digest": None}
    replies = []
    try:
        llm = connect(model)
        row["digest"] = llm.digest()
        for item in items:
            row["requests"] += 1
            res = send(llm, item)
            replies.append(res)
            if res["reasoning"]:
                row["reasoning"] += 1
                row["reasoning_sample"] = row["reasoning_sample"] or res["reasoning"][:300]
        row["accepted"] = row["requests"] > 0
        if not items:
            row["error"] = "nothing to send: no generator answered"
    except LLMError as e:
        row["error"] = str(e)
    log(f"{role:9s} {model:22s} {row['requests']:3d} requests, accepted={row['accepted']}, "
        f"{row['reasoning']} with reasoning, digest {(row['digest'] or 'NONE')[:19]} {row['error'] or ''}")
    return row, replies


def run(ds: Dataset, connect: Callable[[str], LLM], log=print) -> list[dict]:
    chunk_text = {c["id"]: c["text"] for c in ds.chunks}
    trials = [(q, generate.context_for(c, q, chunk_text, runs={})[0])
              for q in ds.queries[:N_QUERIES] for c in config.ANCHORS]
    report, answers = [], []
    for model in config.GENERATORS:
        row, replies = _check(model, "generator", connect, trials,
                              lambda llm, t: generate.ask(llm, t[0]["query"], t[1]), log)
        answers += [(q, r["text"]) for (q, _), r in zip(trials, replies)]
        report.append(row)
    for model in config.JUDGES:
        row, _ = _check(model, "judge", connect, answers,
                        lambda llm, a: judge.ask(llm, a[0]["query"], a[0]["answers"], a[1]), log)
        report.append(row)
    return report


def passed(report: list[dict]) -> bool:
    return all(r["accepted"] and not r["reasoning"] and r["digest"] for r in report)
