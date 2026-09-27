"""Throwaway pilot probe, generation half: headroom, throughput, repeatability.

Reads the retrieval probe's outputs from ./out/. Generator: a stand-in served by Ollama.
Scores answers with cheap reference-based metrics only (no judge).
"""
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
MODEL = "qwen3.5:9b"
N = 50
K = 5
REPEAT_N = 20
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 64}
CONDITIONS = ["no_context", "oracle", "bm25", "minilm-l6", "bge-small", "bge-base"]

SYSTEM_CTX = ("Answer the question using the context. Reply with only the short answer "
              "(a few words, or one sentence at most).")
SYSTEM_NO = "Answer the question. Reply with only the short answer (a few words, or one sentence at most)."

STOP = set("a an the of in on at to for and or is was are were be by with as from that this it its his her their "
           "what which who whom when where why how did does do".split())


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def chat(system, user):
    body = json.dumps({"model": MODEL, "stream": False, "think": False, "options": OPTIONS,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if attempt == 7:
                raise
            log("server error", e.code, "- retrying")
            with (OUT / "server_errors.log").open("a") as ef:
                ef.write(f"{time.strftime('%H:%M:%S')} HTTP {e.code}" + chr(10))
            time.sleep(20)
    return {"answer": d["message"]["content"].strip(), "wall_s": round(time.time() - t0, 2),
            "prompt_tokens": d.get("prompt_eval_count"), "prompt_ns": d.get("prompt_eval_duration"),
            "gen_tokens": d.get("eval_count"), "gen_ns": d.get("eval_duration")}


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower())


def toks(s):
    return [t for t in norm(s).split() if t not in STOP]


def score(answer, refs):
    a = " " + " ".join(norm(answer).split()) + " "
    contains = float(any((" " + " ".join(norm(r).split()) + " ") in a for r in refs if r.strip()))
    at = set(toks(answer))
    recalls = [len(set(toks(r)) & at) / len(set(toks(r))) for r in refs if toks(r)]
    return {"containment": contains, "token_recall": max(recalls) if recalls else 0.0}


def prompt(q, ctx_chunks):
    if ctx_chunks is None:
        return SYSTEM_NO, f"Question: {q['query']}"
    ctx = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(ctx_chunks))
    return SYSTEM_CTX, f"Context:\n{ctx}\n\nQuestion: {q['query']}"


def main():
    datasets = sys.argv[1:] or ["repliqa4", "mirage"]
    for name in datasets:
        queries = json.loads((OUT / f"queries_{name}.json").read_text(encoding="utf-8"))[:N]
        chunk_text = dict(map(tuple, json.loads((OUT / f"chunks_{name}.json").read_text(encoding="utf-8"))))
        ranks = {}
        for c in CONDITIONS[2:]:
            f = OUT / f"ranks_{name}_{c}.jsonl"
            if f.exists():
                ranks[c] = {r["qid"]: r for r in map(json.loads, f.open(encoding="utf-8"))}
            else:
                log("missing ranks, skipping condition", name, c)
        out_file = OUT / f"gen_{name}.jsonl"
        done = set()
        if out_file.exists():
            done = {(r["qid"], r["condition"], r["rep"]) for r in map(json.loads, out_file.open(encoding="utf-8"))}
        with out_file.open("a", encoding="utf-8") as f:
            for rep in (0, 1):
                for c in CONDITIONS:
                    if c not in ("no_context", "oracle") and c not in ranks:
                        continue
                    if rep == 1 and c not in ("oracle", "bm25"):
                        continue
                    for q in (queries if rep == 0 else queries[:REPEAT_N]):
                        if (q["qid"], c, rep) in done:
                            continue
                        if c == "no_context":
                            ctx = None
                        elif c == "oracle":
                            ctx = [chunk_text[g] for g in q["gold"]][:K]
                        else:
                            ctx = [chunk_text[i] for i in ranks[c][q["qid"]]["top10"][:K]]
                        res = chat(*prompt(q, ctx))
                        row = {"qid": q["qid"], "condition": c, "rep": rep, **res, **score(res["answer"], q["answers"])}
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                log("done", name, c, "rep", rep)


if __name__ == "__main__":
    main()
