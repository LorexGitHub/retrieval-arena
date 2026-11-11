import mteb, json
ids = """sentence-transformers/all-MiniLM-L6-v2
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
manu/sentence_croissant_alpha_v0.4
intfloat/multilingual-e5-small
sentence-transformers/LaBSE
sentence-transformers/static-retrieval-mrl-en-v1
ibm-granite/granite-embedding-125m-english
Jaume/gemma-2b-embeddings
ibm-granite/granite-embedding-small-english-r2
infly/inf-retriever-v1-1.5b
MongoDB/mdbr-leaf-mt
Tarka-AIR/Tarka-Embedding-150M-V1
Omartificial-Intelligence-Space/Arabic-MiniLM-L12-v2-all-nli-triplet
nomic-ai/nomic-embed-text-v2-moe
manu/sentence_croissant_alpha_v0.2
sergeyzh/rubert-tiny-turbo
jinaai/jina-embedding-s-en-v1
codefuse-ai/F2LLM-v2-8B
bigscience/sgpt-bloom-7b1-msmarco""".split()
KEYS = ["NQ","NaturalQuestions","PopQA","TriviaQA","HotpotQA","MSMARCO","FEVER","DROP","IfQA","Wikipedia","RepLiQA","MIRAGE"]
for i in ids:
    try:
        m = mteb.get_model_meta(i)
    except Exception as e:
        print(i, "| NO META", type(e).__name__); continue
    td = m.training_datasets
    if td is None: tds = "UNKNOWN"
    else:
        names = sorted(td if isinstance(td,(set,list)) else td.keys())
        hit = [n for n in names if any(k.lower() in n.lower() for k in KEYS)]
        tds = f"{len(names)} listed; QA/wiki-related: {hit}"
    print(f"{i} | release {m.release_date} | train: {tds}")
