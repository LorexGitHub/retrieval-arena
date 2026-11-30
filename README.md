<p align="center"><img src="assets/logo.svg" width="96" alt="retrieval-arena logo"></p>

# retrieval-arena

retrieval-arena measures how well retrieval metrics such as Hit@k, MRR and nDCG predict whether a
RAG pipeline answers a question correctly.

For each query, BM25 and a set of open embedding models retrieve chunks from the dataset's corpus.
Local LLMs answer the query from each retriever's chunks, from the gold chunks (Oracle) and from no
context at all (No-Context). A panel of LLM judges grades every answer as correct or incorrect. The
trial table links each retrieval result to the verdict on its answer, and `arena/stats.py` estimates
how well each metric predicts correctness.

All inference runs locally. Sentence Transformers embeds the corpora, and
[Ollama](https://ollama.com) serves the generators and judges.

## Requirements

- Python 3.12
- Ollama, on the same machine or on a GPU server you can reach over HTTP
- A GPU is strongly recommended. The largest models are `granite4.1:30b` and `llama3.3:70b`.

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest
```

The tests take about a minute and download nothing.

Pull the generators and judges named in `arena/config.py`, then check that everything is in place:

```powershell
ollama pull nemotron-3-nano:4b; ollama pull qwen3.5:9b; ollama pull granite4.1:30b
ollama pull gemma4:12b; ollama pull mistral-small3.2:24b; ollama pull llama3.3:70b
python -m arena check
```

## Smoke test

```powershell
python -m arena smoke
```

This runs 20 RepLiQA queries end to end with two small embedding models and writes to `data/smoke/`.
At the end it prints Hit@5, judge correctness and token recall per generator and condition. Oracle
should score clearly above No-Context.

## A full run

Run the stages in this order, once per dataset (`repliqa` or `mirage`). Every stage resumes where it
stopped, so you can interrupt it at any time.

```powershell
python -m arena corpus     --dataset repliqa   # corpus and 1,000 sampled queries from Hugging Face
python -m arena retrieve   --dataset repliqa   # BM25 and every embedding model
python -m arena generate   --dataset repliqa   # every generator, every condition
python -m arena judge      --dataset repliqa   # every judge
python -m arena similarity --dataset repliqa   # semantic similarity of answer and reference
python -m arena score      --dataset repliqa   # trials.parquet and manifest.json
python -m arena status     --dataset repliqa   # progress
```

150 of the 1,000 queries form the exploration set and the rest form the confirmation set.
`generate`, `judge` and `similarity` take `--set exploration` or `--set confirmation` to run one of
them. `--generator` and `--judge` run a single model. `arena/prereg.py` refuses to judge or score a
confirmation query until the tag `prereg-analysis` exists and the analysis code matches it.

After `score`, `notebooks/analysis.ipynb` reads `trials.parquet` and produces the tables and figures.
`geometry`, `hybrid` and `stopping-rule` add the embedding-space comparison, a BM25 hybrid table and
the stability check.

## Inference on another machine

Point `OLLAMA_URL` at the remote server. Then send every model the exact request of the run once:

```powershell
$env:OLLAMA_URL = "http://<gpu-host>:11434"
python -m arena check-models --dataset repliqa
```

Each generator answers 20 trials and each judge grades every answer. The check passes when every
model accepts the request, returns no reasoning text and reports a digest. `hpc/` holds Slurm jobs
that run the whole pipeline on a cluster, see [hpc/README.md](hpc/README.md).

## Judge validation

Human labels validate the judges on a sample of exploration trials:

```powershell
python -m arena annotate --make                  # draw the label sample from both datasets
python -m arena annotate --make-rater NAME       # one sheet per further rater
python -m arena annotate --sheet <sheet.csv>     # label a sheet in the terminal
python -m arena retest   --dataset repliqa       # tie-break judge on the labelled items
python -m arena agreement                        # Krippendorff's alpha, panel against the human majority
```

Raters without a Python setup use `rater-kit/` and the rule in
[docs/labelling-rule.md](docs/labelling-rule.md).

## Where things land

Each dataset gets a folder under `data/main/`, which git ignores.

| File | Contents |
|---|---|
| `corpus.jsonl`, `queries.jsonl` | The chunks and the query sample with gold chunks |
| `runs/<condition>.jsonl` | The top 100 chunk ids and scores per query and retriever |
| `generations.jsonl` | One answer per query, condition and generator |
| `judgments.jsonl` | One verdict per answer and judge |
| `trials.parquet` | The trial table the analysis reads |
| `manifest.json` | Model digests and the dataset and model revisions |

| Variable | Default | Effect |
|---|---|---|
| `ARENA_DATA_DIR` | `data/main` | Where the run data goes |
| `ARENA_CACHE_DIR` | `<data dir>/cache` | Where corpus embeddings are cached |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | The Ollama server for generators and judges |

## Documentation

- [docs/spec.md](docs/spec.md) is the design, and [docs/spec-amendments.md](docs/spec-amendments.md)
  records every change to it.
- [docs/analysis-plan.md](docs/analysis-plan.md) fixes the analysis before any confirmation verdict.
- [docs/RUNNING.md](docs/RUNNING.md) walks through a full run with timings.
- [CONTEXT.md](CONTEXT.md) defines the terms, such as condition, trial and verdict.
- `docs/research/` holds the notes behind each design decision and the reports of the test runs.

## Licence

MIT, see [LICENSE](LICENSE). The datasets and models keep their own licences.
