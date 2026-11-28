# retrieval-arena

The experiment harness for the bachelor thesis "Prädiktive Validität von Retrieval-Metriken in
RAG-Pipelines". It tests how well retrieval metrics such as Hit@k predict the quality of the
answers a RAG pipeline generates.

For each query of RepLiQA and MIRAGE, BM25 and a roster of open embedding models retrieve chunks
from the dataset's corpus. Three generators answer from each retriever's chunks and from the anchor
conditions (Oracle, No-Context). A panel of three LLM judges grades each answer. The trial table
then links retrieval hits to answer correctness, and `arena/stats.py` estimates how well each metric
predicts it.

## Documents

- [docs/spec.md](docs/spec.md) is the specification and
  [docs/spec-amendments.md](docs/spec-amendments.md) records every change to it.
- [docs/analysis-plan.md](docs/analysis-plan.md) is the frozen analysis plan.
- [docs/RUNNING.md](docs/RUNNING.md) runs the harness on a PC, and [hpc/README.md](hpc/README.md)
  runs it on an HPC cluster.
- [docs/labelling-rule.md](docs/labelling-rule.md) is the rule the human raters label with.
  `rater-kit/` holds the scripts they run.
- [CONTEXT.md](CONTEXT.md) defines the domain terms.
- `docs/research/` holds the research notes behind each decision and the reports of the test runs.
- `openwiki/` is a generated index of the code, see [openwiki/quickstart.md](openwiki/quickstart.md).

## Layout

| Path | Contents |
|---|---|
| `arena/` | The harness, run as `python -m arena <command>` |
| `tests/` | The test suite (`python -m pytest`) |
| `notebooks/analysis.ipynb` | The analysis of one run |
| `hpc/` | Slurm jobs and scripts for the cluster run |
| `rater-kit/` | The labelling tool for the human raters |
| `.scratch/main-run/issues/` | The tickets of the main run |
| `prototypes/` | Throwaway viewers over test-run data |
| `data/` | Run data, not in git: `main/`, `trial-run/`, `smoke/`, `practice/` |

## Quick start

Python 3.12 and [Ollama](https://ollama.com) are required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest
python -m arena check
python -m arena smoke
```

`python -m arena --help` lists every stage. The stages run in this order:
`corpus → retrieve → generate → judge → similarity → score`, plus `annotate`, `retest` and
`agreement` for the judge validation. Every stage resumes where it stopped. `ARENA_DATA_DIR`
moves the run data away from `data/main/`.
