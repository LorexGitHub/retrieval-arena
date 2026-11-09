from datasets import load_dataset
from collections import Counter
import re
norm = lambda s: re.sub(r"\s+"," ",re.sub(r"[^a-z0-9 ]"," ",s.lower())).strip()
m = load_dataset("nlpai-lab/mirage", split="train", revision="555802bf1c7da0e17a04d2654cfde6608f4d4c90")
print("MIRAGE rows", len(m), Counter(m["source"]))
nq = {s: set(map(norm, load_dataset("google-research-datasets/nq_open", split=s)["question"])) for s in ["train","validation"]}
print({k:len(v) for k,v in nq.items()})
qs = [norm(r["query"]) for r in m if str(r["source"]).lower() in ("naturalqa",)]
print("MIRAGE NQ queries", len(qs))
for s,S in nq.items():
    print(s, sum(q in S for q in qs))
print("neither", sum(q not in nq["train"] and q not in nq["validation"] for q in qs))
print("examples:", qs[:3])
