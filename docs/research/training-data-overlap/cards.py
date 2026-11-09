"""Check embedding model cards (README and `datasets:` metadata) for the evaluation datasets.

For each model: Hugging Face createdAt, the datasets the card's metadata declares, and which of the
keywords occur in the README. Run: python -I cards.py
"""
import json, re, urllib.request

IDS = """sentence-transformers/all-MiniLM-L6-v2
sentence-transformers/all-MiniLM-L12-v2
intfloat/e5-small-v2
thenlper/gte-small
BAAI/bge-small-en-v1.5
sentence-transformers/all-mpnet-base-v2
BAAI/bge-base-en-v1.5
nomic-ai/nomic-embed-text-v1.5
BAAI/bge-large-en-v1.5
Qwen/Qwen3-Embedding-0.6B
Qwen/Qwen3-Embedding-4B
Qwen/Qwen3-Embedding-8B
ibm-granite/granite-embedding-small-english-r2
Tarka-AIR/Tarka-Embedding-150M-V1
MongoDB/mdbr-leaf-mt
codefuse-ai/F2LLM-v2-8B""".split()
KEYS = {"RepLiQA": r"repliqa", "MIRAGE": r"\bmirage\b", "PopQA": r"popqa",
        "NQ": r"natural.?questions|\bnq\b|nq_open|nq-open", "TriviaQA": r"trivia.?qa",
        "HotpotQA": r"hotpot", "MS MARCO": r"ms.?marco"}


def get(url):
    return urllib.request.urlopen(url, timeout=60).read().decode("utf8", "ignore")


for i in IDS:
    info = json.loads(get(f"https://huggingface.co/api/models/{i}"))
    declared = [t[len("dataset:"):] for t in info.get("tags", []) if t.startswith("dataset:")]
    card = get(f"https://huggingface.co/{i}/raw/main/README.md")
    found = [k for k, p in KEYS.items() if re.search(p, card, re.I)]
    hit = [d for d in declared if re.search("|".join(KEYS.values()), d, re.I)]
    print(f"{i}\tcreated {info.get('createdAt','')[:10]}\tdeclared {len(declared)} (QA: {hit})\tREADME mentions {found}")
