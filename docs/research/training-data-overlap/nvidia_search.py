"""Full-text search of NVIDIA's open Nemotron post-training sets for RepLiQA strings.

Uses the Hugging Face dataset viewer /search endpoint. ServiceNow/repliqa itself is the positive
control. `partial: true` in a response means only the first part of a large split is indexed.
On 2026-11-06 the endpoint refused anonymous requests; set HF_TOKEN to authenticate.
Run: python -I nvidia_search.py
"""
import json, os, time, urllib.parse, urllib.request

QUERIES = ["Hurricane Elara", "Central NY Tech Wave", "Sri Ganganagar street art", "repliqa"]
TARGETS = [("ServiceNow/repliqa", s) for s in ("repliqa_0", "repliqa_4")] + [
    ("nvidia/Nemotron-Post-Training-Dataset-v1", s) for s in ("chat", "code", "math", "stem", "tool_calling")
] + [("nvidia/Nemotron-Instruction-Following-Chat-v1", s) for s in ("chat_if", "structured_outputs")] + [
    ("nvidia/Nemotron-Science-v1", s) for s in ("MCQ", "RQA")]


def search(ds, split, q):
    url = "https://datasets-server.huggingface.co/search?" + urllib.parse.urlencode(
        dict(dataset=ds, config="default", split=split, query=q, offset=0, length=1))
    for _ in range(3):
        try:
            req = urllib.request.Request(url)
            if os.getenv("HF_TOKEN"):
                req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
            d = json.load(urllib.request.urlopen(req, timeout=60))
            return d.get("num_rows_total"), d.get("partial")
        except Exception as e:
            err = e
            time.sleep(3)
    return f"error: {err}", None


for ds, split in TARGETS:
    for q in QUERIES:
        hits, partial = search(ds, split, q)
        print(f"{ds}\t{split}\t{q}\thits={hits}\tpartial={partial}")
