import sys, re, collections
sys.path.insert(0, sys.argv[1])
from arena import datasets as D
from datasets import load_dataset
norm = lambda s: re.sub(r"\s+"," ",re.sub(r"[^a-z0-9 ]"," ",s.lower())).strip()
ds = D.load_hf("mirage")
s = D.extend_sample(ds.queries, D.first_sample("mirage"))
nq = set(map(norm, load_dataset("google-research-datasets/nq_open", split="train")["question"]))
for name, part in [("all 1400", s), ("confirmation", [q for q in s if not q["exploration"]])]:
    src = collections.Counter(q["source"] for q in part)
    inq = sum(q["source"]=="naturalqa" and norm(q["query"]) in nq for q in part)
    print(name, len(part), dict(src), "NQ-train verbatim:", inq)
