"""Per-trial metrics. Pure functions, no models loaded.

Retrieval metrics take the ranked chunk ids, the gold set and the cutoff k; they handle any
number of gold chunks (RepLiQA averages 1.05). Answer metrics compare an answer with one or
more reference answers and take the best match.
"""
from __future__ import annotations

import math
import re
import string

ABSTAIN_RE = re.compile(
    r"\b(i (do not|don't|cannot|can't) (know|answer|find|determine)|not (mentioned|provided|stated|found|specified)"
    r"|no (information|mention)|cannot be determined|unknown|unable to (answer|determine|find)"
    r"|(text|context|document|passage)s? (does not|doesn't|do not|don't) (mention|contain|provide|specify|state|say|include))\b",
    re.IGNORECASE,
)

STOPWORDS = set(
    "a an the of in on at to for and or is was are were be by with as from that this it its his her their "
    "what which who whom when where why how did does do".split()
)


# --------------------------------------------------------------------------- retrieval

def first_gold_rank(ranked: list[str], gold: set[str] | list[str]) -> int | None:
    gold = set(gold)
    return next((i + 1 for i, c in enumerate(ranked) if c in gold), None)


def retrieval_metrics(ranked: list[str], gold: set[str] | list[str], k: int) -> dict[str, float]:
    gold = set(gold)
    top = ranked[:k]
    rels = [1 if c in gold else 0 for c in top]
    found = sum(rels)
    first = next((i + 1 for i, r in enumerate(rels) if r), None)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return {
        f"hit@{k}": float(found > 0),
        f"mrr@{k}": 1.0 / first if first else 0.0,
        f"ndcg@{k}": dcg / idcg if idcg else 0.0,
        f"precision@{k}": found / k,           # divided by k, not by chunks returned
        f"recall@{k}": found / len(gold) if gold else 0.0,
        f"gold_found@{k}": float(found),
    }


# --------------------------------------------------------------------------- answers

def normalize(s: str) -> str:
    """SQuAD-style: lowercase, drop punctuation and articles, squeeze whitespace."""
    s = s.lower()
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def content_tokens(s: str) -> list[str]:
    return [t for t in normalize(s).split() if t not in STOPWORDS]


def exact_match(answer: str, refs: list[str]) -> float:
    a = normalize(answer)
    return float(any(a == normalize(r) for r in refs if r.strip()))


def containment(answer: str, refs: list[str]) -> float:
    a = f" {normalize(answer)} "
    return float(any(f" {normalize(r)} " in a for r in refs if normalize(r)))


def token_recall(answer: str, refs: list[str]) -> float:
    at = set(content_tokens(answer))
    vals = [len(set(content_tokens(r)) & at) / len(set(content_tokens(r))) for r in refs if content_tokens(r)]
    return max(vals) if vals else 0.0


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l_f1(answer: str, refs: list[str]) -> float:
    at = normalize(answer).split()
    best = 0.0
    for r in refs:
        rt = normalize(r).split()
        lcs = _lcs(at, rt)
        if lcs == 0:
            continue
        p, rc = lcs / len(at), lcs / len(rt)
        best = max(best, 2 * p * rc / (p + rc))
    return best


def is_abstention(answer: str) -> bool:
    a = answer.strip()
    return not a or bool(ABSTAIN_RE.search(a))


def answer_metrics(answer: str, refs: list[str]) -> dict[str, float]:
    return {
        "exact_match": exact_match(answer, refs),
        "containment": containment(answer, refs),
        "token_recall": token_recall(answer, refs),
        "rouge_l": rouge_l_f1(answer, refs),
        "abstained": float(is_abstention(answer)),
    }
