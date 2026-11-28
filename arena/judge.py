"""Stage `judge`: one judge's correctness vote on every generation, keyed by (qid, condition,
generator, judge), and, from the tie-break judge only, the secondary faithfulness/relevancy call on
a 1-in-5 query subsample of trials with context (spec §6, spec amendments §0).

A verdict that cannot be parsed is stored with status "parse_error", never as a missing value
that looks like "not applicable". A rerun asks again for every primary verdict that is not "ok"; the new
line supersedes the old one, since readers keep the last line per key.

`panels` turns the votes of config.JUDGES into one panel verdict per trial (spec amendments §1.1). On
confirmation queries the last judge is asked only where the others disagree or a vote is invalid.

Writes data/main/<dataset>/judgments.jsonl and secondary.jsonl, resumable.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from . import config, prompts
from .datasets import Dataset
from .io import Appender, generator_of, read_jsonl, sha, trial_key, verdict_key
from .llm import LLM


def parse_json(text: str) -> dict | None:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            v = json.loads(m.group(0))
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            pass
    return None


def parse_correct(text: str) -> bool | None:
    v = parse_json(text)
    if v is not None and isinstance(v.get("correct"), bool):
        return v["correct"]
    low = text.lower()
    has_t = re.search(r"\btrue\b|\bcorrect\b", low) and not re.search(r"\bincorrect\b", low)
    has_f = re.search(r"\bfalse\b|\bincorrect\b", low)
    if has_t and not has_f:
        return True
    if has_f and not has_t:
        return False
    return None


def verdict_column(judge: str) -> str:
    """Trials-table column of one judge's vote: gemma4:12b -> verdict_gemma4_12b (spec amendments §1.4)."""
    return "verdict_" + re.sub(r"[^0-9A-Za-z]+", "_", judge)


@dataclass(frozen=True)
class Panel:
    votes: dict[str, int | None]  # every configured judge; None unless its verdict is ok
    correct: int | None           # the panel verdict
    status: str                   # ok | no_panel_verdict | parse_error (awaits the retry) | missing


def settled(got: dict[str, dict | None]) -> bool:
    """The judges before the last of config.JUDGES gave the same valid vote, so the last cannot change the
    panel verdict and is not asked on confirmation queries (spec amendments §1.1, 2026-11-06). `got` maps
    each judge to its latest verdict row or None."""
    if len(config.JUDGES) < 3:
        return False
    first = [got.get(j) for j in config.JUDGES[:-1]]
    return all(r is not None and r["status"] == "ok" for r in first) and len({r["correct"] for r in first}) == 1


def panels(rows: Iterable[dict], trials: Iterable[tuple[str, str, str]]) -> dict[tuple[str, str, str], Panel]:
    """The panel of config.JUDGES on each trial, from verdict rows (later lines win). A verdict that
    cannot be parsed counts as invalid only once it was asked twice, i.e. after the retry of the
    judge stage; until then the trial has no panel verdict, and none while a judge has not graded it."""
    judges = config.JUDGES
    latest: dict[tuple[str, str, str, str], dict] = {}
    asked: Counter = Counter()
    for r in rows:
        if r["judge"] in judges:
            latest[verdict_key(r)] = r
            asked[verdict_key(r)] += 1
    hashes = {r.get("prompt_hash") for r in latest.values()}
    if len(hashes) > 1:
        raise ValueError(f"judge outputs were made with different prompts {hashes}; re-run them consistently")
    out = {}
    for t in trials:
        got = {j: latest.get((*t, j)) for j in judges}
        votes = {j: r["correct"] if r and r["status"] == "ok" else None for j, r in got.items()}
        if got[judges[-1]] is None and settled(got):
            out[t] = Panel(votes, votes[judges[0]], "ok")
        elif None in got.values():
            out[t] = Panel(votes, None, "missing")
        elif any(r["status"] != "ok" and asked[(*t, j)] < 2 for j, r in got.items()):
            out[t] = Panel(votes, None, "parse_error")
        else:
            correct = panel_verdict(votes, judges[0])
            out[t] = Panel(votes, correct, "ok" if correct is not None else "no_panel_verdict")
    return out


def panel_verdict(votes: dict[str, int | None], tie_break: str) -> int | None:
    """The panel rule (spec amendments §1.1). `votes` holds every configured judge's 0 or 1, or None
    for a verdict still unreadable after the retry. Three valid votes give the majority, two that
    agree theirs, two that disagree the tie-break judge's if it is one of them; fewer give none.
    A panel of one judge decides alone."""
    if len(votes) == 1:
        return next(iter(votes.values()))
    valid = {j: v for j, v in votes.items() if v is not None}
    if len(valid) < 2:
        return None
    ones = sum(valid.values())
    if 2 * ones != len(valid):
        return int(2 * ones > len(valid))
    return valid.get(tie_break)


def in_secondary_sample(qid: str) -> bool:
    """Query-level subsample, so every condition of a sampled query is scored (paired)."""
    return int(sha(f"secondary|{qid}", 8), 16) % config.SECONDARY_EVERY == 0


def ask(llm: LLM, query: str, refs: list[str], answer: str) -> dict:
    """The judge request of every verdict (spec §6); `check-models` sends it too."""
    system, user = prompts.judge_prompt(query, refs, answer)
    return llm.chat(system, user, options=config.JUDGE_OPTIONS, schema=prompts.JUDGE_SCHEMA)


def judge_one(llm: LLM, query: str, refs: list[str], answer: str) -> dict:
    res = ask(llm, query, refs, answer)
    verdict = parse_correct(res["text"])
    return {"correct": None if verdict is None else int(verdict),
            "status": "ok" if verdict is not None else "parse_error", "raw": res["text"][:300],
            "judge": llm.model, "wall_s": res["wall_s"]}


def run(ds: Dataset, llm: LLM, secondary: bool = True, limit: int | None = None, log=print) -> int:
    d = config.dataset_dir(ds.name)
    keep = {q["qid"] for q in (ds.queries[:limit] if limit else ds.queries)}
    gens = [g for g in read_jsonl(d / "generations.jsonl") if g["qid"] in keep]
    qmap = {q["qid"]: q for q in ds.queries}
    chunk_text = {c["id"]: c["text"] for c in ds.chunks}

    out = d / "judgments.jsonl"
    latest = {verdict_key(r): r for r in read_jsonl(out)}
    done = {k for k, r in latest.items() if r.get("status") == "ok"}
    todo = [g for g in gens if (*trial_key(g), llm.model) not in done]
    if len(config.JUDGES) > 2 and llm.model == config.JUDGES[-1]:
        todo = [g for g in todo if qmap[g["qid"]]["exploration"]
                or not settled({j: latest.get((*trial_key(g), j)) for j in config.JUDGES})]
    log(f"judge {ds.name} with {llm.model}: {len(todo)} verdicts to go")
    n = 0
    with Appender(out) as w:
        for i, g in enumerate(todo):
            q = qmap[g["qid"]]
            r = judge_one(llm, q["query"], q["answers"], g["answer"])
            w.write({"qid": g["qid"], "condition": g["condition"], "generator": generator_of(g), **r,
                     "prompt_hash": prompts.PROMPT_HASHES["judge"]})
            n += 1
            if (i + 1) % 50 == 0:
                log(f"  {i + 1}/{len(todo)}")

    if not secondary or llm.model != config.JUDGES[0]:
        return n
    out2 = d / "secondary.jsonl"
    done2 = {trial_key(r) for r in read_jsonl(out2)}
    todo2 = [g for g in gens if g["context_ids"] and in_secondary_sample(g["qid"]) and trial_key(g) not in done2]
    log(f"secondary {ds.name}: {len(todo2)} to go")
    with Appender(out2) as w:
        for g in todo2:
            q = qmap[g["qid"]]
            system, user = prompts.secondary_prompt(q["query"], [chunk_text[c] for c in g["context_ids"]], g["answer"])
            res = llm.chat(system, user, options=config.JUDGE_OPTIONS, schema=prompts.SECONDARY_SCHEMA)
            v = parse_json(res["text"]) or {}
            faithful = prompts.FAITHFUL_SCORE.get(str(v.get("faithful", "")).lower())
            relevant = v.get("relevant") if isinstance(v.get("relevant"), bool) else None
            ok = faithful is not None and relevant is not None
            w.write({"qid": g["qid"], "condition": g["condition"], "generator": generator_of(g),
                     "faithfulness": faithful,
                     "relevancy": None if relevant is None else int(relevant),
                     "status": "ok" if ok else "parse_error", "raw": res["text"][:300], "judge": llm.model,
                     "prompt_hash": prompts.PROMPT_HASHES["secondary"]})
    return n
