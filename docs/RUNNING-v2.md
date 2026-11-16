# Running retrieval-arena v2

Everything runs on your PC (Windows, PowerShell, inside the `retrieval-arena` folder). Every
command **resumes** where it stopped, so you can interrupt with Ctrl+C or reboot at any time.
The spec is [spec-v2.md](spec-v2.md).

## 0. One-time setup (≈ 20 min)

```powershell
cd C:\Users\David\Desktop\Development\UNI\Thesis\retrieval-arena
py -3.12 -m venv .venv-v2
.\.venv-v2\Scripts\Activate.ps1
pip install -r requirements-v2.txt
python -m pytest            # 51 tests, ~10 s, no downloads
```

Ollama (already installed for the pilot): pull the generators and judges of `arena/config.py` once.

```powershell
ollama pull nemotron-3-nano:4b; ollama pull qwen3.5:9b; ollama pull granite4.1:30b   # generators
ollama pull gemma4:12b; ollama pull llama3.3:70b; ollama pull mistral-small3.2:24b   # judges
python -m arena check       # all packages present, every model pulled
```

`config.GENERATORS` and `config.JUDGES` change only by amending the spec. `generate --generator TAG`
and `judge --judge TAG` run one of them; by default every one runs. `check`, `generate` and `judge`
refuse a judge that shares a family with a generator or with another judge, and a Llama-3.1-8B
generator (spec §4, spec amendments §0).

Before the HPC run, point `OLLAMA_URL` at the HPC's `ollama serve` and send every model the run's
own request (spec amendments §9 step 2; needs `corpus` first):

```powershell
$env:OLLAMA_URL="http://<hpc-host>:11434"
python -m arena check-models --dataset repliqa   # -> data/v2/repliqa/model_check.json
```

Each generator answers 20 trials (10 queries under Oracle and No-Context) and each judge grades
every answer, with temperature 0, seed 42, `num_ctx` 8192, the output limit and `think: false`.
It passes when all six models accept the request, return no reasoning text and have a digest; the
manifest records the digests. A refused request shows the server's reason. Keep the output with
the run notes.

## 1. Smoke test (≈ 30–40 min)

```powershell
python -m arena smoke
```

20 RepLiQA queries, BM25 + MiniLM-L6 + bge-small, all 4+ conditions, through generation, judge
and scoring, into `data/v2-smoke/`. The corpus vectors it computes are reused by the main run.
At the end it prints Hit@5, judge correctness and token recall per generator and condition: Oracle
should be clearly above No-Context. If anything fails here, send me the output.

## 2. Retrieval: RepLiQA (overnight, Ollama may be closed)

```powershell
python -m arena corpus   --dataset repliqa      # downloads repliqa_4, writes corpus + 1,000 queries
python -m arena retrieve --dataset repliqa      # BM25, then 10 embedding models, one after another
python -m arena status   --dataset repliqa
```

Embedding runs on the CPU: minutes for the small models, ~1 h for bge-base, a few hours each for
bge-large, nomic and Qwen3. Progress and ETA are printed. **Don't run generation at the same
time** (the pilot's server crashes came from memory pressure).

If Qwen3-Embedding is unusably slow (ETA of many hours per thousand chunks) or fails, stop it and
run the spec's fallback instead:

```powershell
python -m arena retrieve --dataset repliqa --models gte-base --skip-bm25
```

## 3. Exploration set (150 queries) + judge validation (≈ 4 h compute + your annotation time)

This validates the judge **before** spending ~14 h on judging.

```powershell
python -m arena generate --dataset repliqa --set exploration   # every generator
python -m arena generate --dataset mirage  --set exploration
python -m arena annotate --make                  # the 150-trial label sample of both datasets, blind
python -m arena annotate --make-rater anna       # one sheet per further rater, own order
python -m arena annotate                         # label in the terminal: 1 / 0 / s / q
python -m arena judge    --dataset repliqa --set exploration
python -m arena score    --dataset repliqa
```

The sample is drawn before any judge runs and needs no verdict. Raters label by
[labelling-rule.md](labelling-rule.md), the `dev` rows first. Each fills `human_correct` in their own
`data/v2/labels/annotation_<NAME>.csv` (the author in `annotation.csv`, with `annotate`). Nobody opens
`annotation_key.csv`: it holds the condition, generator and dataset of every item. `annotate --make`
refuses to overwrite an existing sample.

**Handing out a sheet.** Raters need no Python. Zip one folder per rater with `rater-kit/label.bat`,
`rater-kit/label.ps1`, `docs/labelling-rule.md` and their `annotation_<NAME>.csv`, and send it. The
rater unzips it and double-clicks `label.bat`, which runs the PowerShell labeller built into Windows 10
and 11 without changing any Windows setting. It shows one item at a time (1 / 0, b = back, s = skip,
q = quit), saves every answer at once and resumes where the rater stopped. The finished sheet is UTF-8
with the same columns; put the returned file back into `data/v2/labels/` and `agreement` reads it. The
kit is Windows only.

```powershell
python -m arena retest    --dataset repliqa      # judge re-scores the 150 items (test-retest)
python -m arena agreement                        # every rater sheet against the panel, written to
                                                 # data/v2/labels/judge_validation.json
```

`agreement` reads every sheet in `data/v2/labels/` and compares the panel with the human majority on the
120 `val` items (spec amendments §3.4): Krippendorff's α of the panel and of each judge with CIs, α over
all raters and the mean pairwise α among raters, the panel against each rater and against the author alone,
α per generator and per dataset with a `caveat` flag, and one 2 × 2 table per generator. Its `outcome` line
follows §1.3. It also gives α for No-Context, Oracle and retriever trials apart (`by_kind`).

- **`pass`:** the panel reaches α ≥ 0.667; continue.
- **`gemma4:12b alone`:** the panel fails, the tie-break judge reaches 0.667; its verdicts are the outcome.
- **`revise the prompt …`:** look at the `dev` disagreements only, revise `JUDGE_SYSTEM` in
  `arena/prompts.py` once, delete `judgments.jsonl` and `retest.jsonl`, re-judge, re-run `retest`, then
  `agreement --revised` (it always uses the current verdicts; the labels stay).
- **`stop for a new decision`:** the revised panel failed too; the run waits.

`agreement --dataset repliqa` still reads the trial run's single sheet in its dataset directory.

## 4. Main run: RepLiQA (≈ 9 h generation + ≈ 14 h judging)

```powershell
python -m arena generate   --dataset repliqa
python -m arena judge      --dataset repliqa
python -m arena similarity --dataset repliqa
python -m arena score      --dataset repliqa      # data/v2/repliqa/trials.parquet + manifest.json
python -m arena geometry   --dataset repliqa      # data/v2/repliqa/geometry.json: CKA per model pair (spec amendments §6.1)
python -m arena hybrid     --dataset repliqa      # data/v2/repliqa/hybrid.csv: Hit@k of BM25 + each model by RRF (analysis plan, 2026-11-16)
```

Then open `notebooks/analysis_v2.ipynb` (`jupyter lab`), leave `DATASET = "repliqa"`, run all.

## 5. Replication: MIRAGE

Same steps 2 and 4 with `--dataset mirage` (corpus is larger: ≈ 2.4× the embedding time).
The judge validated on RepLiQA is used as is; if time allows, annotate a smaller MIRAGE set too.

## Where things land

```
data/v2/<dataset>/
  corpus.jsonl, queries.jsonl, corpus_info.json
  runs/<condition>.jsonl (+ .meta.json)      top-100 ids and scores per query
  generations.jsonl, judgments.jsonl, secondary.jsonl, similarity.jsonl
  trials.parquet / trials.csv                one row per trial (query, condition, generator)
  manifest.json                              versions, model digests, prompts, seeds
  hybrid.csv                                 Hit@k of BM25, each model and their RRF fusion (descriptive)
  retest.jsonl, judge_validation.json
data/v2/labels/                              annotation.csv, annotation_key.csv, annotation_<NAME>.csv
data/v2/cache/<dataset>/*.npy                corpus vectors per embedding model
```

Keep `data/v2/` out of git except `manifest.json`, `judge_validation.json` and the final
`trials.parquet` (freeze it after the main run).
