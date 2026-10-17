"""Stage `judge`: primary correctness verdict for every generation, and the secondary
faithfulness/relevancy call on a 1-in-5 query subsample of trials with context (spec §6).

A verdict that cannot be parsed is stored with status "parse_error", never as a missing value
that looks like "not applicable". A rerun asks again for every primary verdict that is not "ok"; the new
line supersedes the old one, since readers keep the last line per key.

Writes data/v2/<dataset>/judgments.jsonl and secondary.jsonl, resumable.
"""
from __future__ import annotations

import json
import re

from . import config, prompts
from .datasets import Dataset
from .io import Appender, read_jsonl, sha, trial_key, verdict_key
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
    """Trials-table column of one judge's verdict: gemma4:12b -> verdict_gemma4_12b."""
    return "verdict_" + re.sub(r"[^0-9A-Za-z]+", "_", judge)


def panel_verdict(votes: dict[str, int | None], tie_break: str) -> int | None:
    """Spec amendments §1.1. votes: judge -> 0/1, or None for an invalid verdict (after the retry).
    3 valid: the majority; 2 that agree: theirs; 2 that disagree: the tie-break judge's if it is
    one of them; 0 or 1 valid: none. A single configured judge decides alone."""
    if len(votes) == 1:
        return next(iter(votes.values()))
    valid = {j: v for j, v in votes.items() if v is not None}
    if len(valid) < 2:
        return None
    ones = sum(valid.values())
    if ones * 2 != len(valid):
        return int(ones * 2 > len(valid))
    return valid.get(tie_break)


def in_secondary_sample(qid: str) -> bool:
    """Query-level subsample, so every condition of a sampled query is scored (paired)."""
    return int(sha(f"secondary|{qid}", 8), 16) % config.SECONDARY_EVERY == 0


def judge_one(llm: LLM, query: str, refs: list[str], answer: str) -> dict:
    system, user = prompts.judge_prompt(query, refs, answer)
    res = llm.chat(system, user, options=config.JUDGE_OPTIONS, schema=prompts.JUDGE_SCHEMA)
    verdict = parse_correct(res["text"])
    return {"correct": None if verdict is None else int(verdict),
            "status": "ok" if verdict is not None else "parse_error", "raw": res["text"][:300],
            "judge": res["model"], "wall_s": res["wall_s"]}


def run(ds: Dataset, llm: LLM, secondary: bool = True, limit: int | None = None, log=print) -> int:
    d = config.dataset_dir(ds.name)
    keep = {q["qid"] for q in (ds.queries[:limit] if limit else ds.queries)}
    gens = [g for g in read_jsonl(d / "generations.jsonl") if g["qid"] in keep]
    qmap = {q["qid"]: q for q in ds.queries}
    chunk_text = {c["id"]: c["text"] for c in ds.chunks}

    out = d / "judgments.jsonl"
    latest = {verdict_key(r): r.get("status") for r in read_jsonl(out)}
    done = {k for k, status in latest.items() if status == "ok"}
    todo = [g for g in gens if (*trial_key(g), llm.model) not in done]
    log(f"judge {ds.name} with {llm.model}: {len(todo)} verdicts to go")
    n = 0
    with Appender(out) as w:
        for i, g in enumerate(todo):
            q = qmap[g["qid"]]
            r = judge_one(llm, q["query"], q["answers"], g["answer"])
            w.write({"qid": g["qid"], "condition": g["condition"], "generator": trial_key(g)[2], **r,
                     "judge": llm.model, "prompt_hash": prompts.PROMPT_HASHES["judge"]})
            n += 1
            if (i + 1) % 50 == 0:
                log(f"  {i + 1}/{len(todo)}")

    if not secondary:
        return n
    out2 = d / "secondary.jsonl"
    done2 = {verdict_key(r) for r in read_jsonl(out2)}
    todo2 = [g for g in gens if g["context_ids"] and in_secondary_sample(g["qid"])
             and (*trial_key(g), llm.model) not in done2]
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
            w.write({"qid": g["qid"], "condition": g["condition"], "generator": trial_key(g)[2],
                     "faithfulness": faithful,
                     "relevancy": None if relevant is None else int(relevant),
                     "status": "ok" if ok else "parse_error", "raw": res["text"][:300], "judge": llm.model,
                     "prompt_hash": prompts.PROMPT_HASHES["secondary"]})
    return n
