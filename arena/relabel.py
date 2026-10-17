"""Stage `relabel`: gold chunks by answer containment (review board pre-run step 8).

The gold of a query becomes the windows of its coverage gold (spec §1) that hold at least half of
the reference answer's content words; if none does, the best one. Runs after `corpus` and before
`generate`, since the Oracle reads `gold`.
"""
from __future__ import annotations

import re

from . import config
from .io import read_jsonl, write_jsonl

STOPWORDS = frozenset("the a an of to and in on for is was were be by with at as that this it its from or are "
                      "has have had which who what when".split())
THETA = 0.5              # fixed before looking (board pre-run step 0)
THETA_SENSITIVITY = 0.6  # stored as gold_t06


def _content(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower())) - STOPWORDS


def answer_recall(answer: str, chunk: str) -> float:
    words = _content(answer)
    return len(words & _content(chunk)) / len(words) if words else 1.0


def containment_gold(answers: list[str], candidates: list[str], chunks: dict[str, str], theta: float) -> list[str]:
    recall = {c: max(answer_recall(a, chunks[c]) for a in answers) for c in candidates}
    return [c for c in candidates if recall[c] >= theta] or [max(candidates, key=recall.get)]


def relabel(queries: list[dict], chunks: dict[str, str]) -> list[dict]:
    out = []
    for q in queries:
        coverage = q.get("gold_coverage_ids", q["gold"])
        out.append({**q, "gold": containment_gold(q["answers"], coverage, chunks, THETA),
                    "gold_coverage_ids": coverage,
                    "gold_t06": containment_gold(q["answers"], coverage, chunks, THETA_SENSITIVITY)})
    return out


def run(dataset: str) -> dict:
    d = config.dataset_dir(dataset)
    chunks = {c["id"]: c["text"] for c in read_jsonl(d / "corpus.jsonl")}
    queries = relabel(list(read_jsonl(d / "queries.jsonl")), chunks)
    write_jsonl(d / "queries.jsonl", queries)
    n = len(queries)
    mean = lambda field: round(sum(len(q[field]) for q in queries) / n, 3)  # noqa: E731
    return {"queries": n, "mean_gold": mean("gold"), "multi_gold": sum(len(q["gold"]) > 1 for q in queries),
            "mean_gold_coverage": mean("gold_coverage_ids"), "mean_gold_t06": mean("gold_t06")}
