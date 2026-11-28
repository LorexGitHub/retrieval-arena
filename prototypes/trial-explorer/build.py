"""PROTOTYPE, throwaway. Builds trial-explorer.html: a browsable view of the trial run (RepLiQA, 700 queries,
150 judged) to find insights and examples for the supervisor. Run: python prototypes/trial-explorer/build.py"""
import json, re, pathlib
HERE = pathlib.Path(__file__).parent
TR = HERE.parent.parent / "data/trial-run/repliqa"
L = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]
M = ["bm25", "bge-base", "bge-small", "minilm-l6", "minilm-l12"]
Q = {q["qid"]: q for q in L(TR / "queries.jsonl")}
C = {c["id"]: c["text"] for c in L(TR / "corpus.jsonl")}
G = {(g["qid"], g["condition"]): g["answer"] for g in L(TR / "generations.jsonl")}
V = {(j["qid"], j["condition"]): j["correct"] for j in L(TR / "judgments.jsonl")}
R = {m: {r["qid"]: r["ids"] for r in L(TR / "runs" / f"{m}.jsonl")} for m in M}
STOP = set("the a an of to and in on for is was were be by with at as that this it its from or are what how did does who when which why their his her has have had according".split())
words = lambda s: set(re.findall(r"[a-z0-9]+", s.lower())) - STOP
judged = {q for q, _ in V}
chunks, rows = {}, []
for qid, q in Q.items():
    gold_text = " ".join(C[g] for g in q["gold"])
    qw = words(q["query"])
    row = {"qid": qid, "query": q["query"], "ref": q["answers"][0], "topic": q["topic"], "gold": q["gold"],
           "overlap": round(len(qw & words(gold_text)) / max(1, len(qw)), 2),
           "name": bool(re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+", q["query"][1:])),
           "rank": {m: next((i + 1 for i, d in enumerate(R[m][qid]) if d in q["gold"]), None) for m in M},
           "judged": qid in judged}
    if qid in judged:
        row["top5"] = {m: R[m][qid][:5] for m in M}
        row["ans"] = {c: G[(qid, c)] for c in ["oracle", "no_context"] + M}
        row["ok"] = {c: V[(qid, c)] for c in ["oracle", "no_context"] + M}
        for ids in row["top5"].values():
            for d in ids: chunks[d] = C[d]
        for g in q["gold"]: chunks[g] = C[g]
    rows.append(row)
page = (HERE / "template.html").read_text(encoding="utf-8").replace("/*DATA*/", "const ROWS=" + json.dumps(rows) + ";const CHUNKS=" + json.dumps(chunks) + ";")
(HERE / "trial-explorer.html").write_text(page, encoding="utf-8")
print("wrote", HERE / "trial-explorer.html", f"{len(page)/1e6:.1f} MB")
