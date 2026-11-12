# Running tickets 17 to 20 on the Slurm cluster

This folder runs the main run (tickets 17 to 20 in `.scratch/main-run/issues/`) on the HPC with
`python -m arena <command>`, one Slurm job per stage. It was written without access on 2026-10-22 and
tested on the HPC cluster from 2026-10-23 to 2026-10-29. The last section records what the cluster confirmed.

## Files

- `env.sh` holds every cluster-specific value. Each `__FILL__` is a placeholder for access day.
- `probe.sbatch` is the first job. It reports modules, Python, CUDA, GPUs, quotas, internet and whether
  a user-space `ollama serve` starts on a GPU node.
- `install.sh` (login node) builds the venv from `requirements-v2.txt` and installs Ollama as a user binary.
- `prefetch.sh` (login node) pulls the six Ollama models and runs `prefetch_hf.py`, which fetches every
  Hugging Face model and dataset at its pinned revision and proves each loads offline.
- `stage.sbatch` runs one stage. `submit.sh` chains the stages of a ticket with `afterok` dependencies.
- `run.sh` is the one command for the whole run (section "One command"). It calls `submit.sh`.
- `requeue_test.sh` and `requeue_test.sbatch` test the self-requeue at the time limit on practice data.
- `check_outputs.py` checks each stage's outputs and each ticket's checklist. `run_notebook.py` runs
  the analysis notebook once per dataset and generator (ticket 20).
- `practice.sbatch` runs every stage of tickets 17 to 20 in one GPU job on practice mode's stand-in
  models, in `data/practice/` (about 25 minutes on an H200). It proves the cluster can run the
  pipeline end to end without touching `ARENA_DATA_DIR`.
- `lint.sh` runs shellcheck (or `bash -n`) and compiles the Python files.

## Access-day checklist

1. **Clone with tags.** On the login node: `git clone <remote> retrieval-arena && cd retrieval-arena &&
   git fetch --tags`. Ticket 19 refuses to judge confirmation queries unless the tag `prereg-analysis`
   is an ancestor of HEAD and the analysis code matches it. A folder copied from Windows instead
   carries CRLF line endings, which git on Linux reads as changes to every file; run
   `git checkout -- arena/` after the copy, or the guard refuses.
2. **Probe.** `sbatch -p <gpu-partition> [-A <account>] hpc/probe.sbatch`, then read
   `arena-probe-<jobid>.out`. Partition and account come from `sinfo -s` and
   `sacctmgr show assoc user=$USER`, or the welcome mail.
3. **Fill in `env.sh`** from the probe output:

   | probe section | env.sh values |
   |---|---|
   | Slurm | `SLURM_ACCOUNT`, `CPU_PARTITION`, `GPU_PARTITION`, `SLURM_QOS`, the `TIME_*` limits (set each to the partition maximum) |
   | GPUs | `GPU_GRES_GEN`, `GPU_GRES_JUDGE`. llama3.3:70b needs about 48 GB, so a 40 GB card needs `gpu:2` |
   | modules | `HPC_MODULES`, with a Python 3.12 module, the version `requirements-v2.txt` names |
   | disk | `SCRATCH_DIR`, `ARENA_DATA_DIR` (storage that is not purged), and check about 140 GB free |
   | internet | `COMPUTE_HAS_INTERNET=1` only if huggingface.co answered from the compute node |

4. **Install** on the login node: `bash hpc/install.sh`. It ends with the test suite on the cluster's
   Python. If the login node has no internet either, stop here: the models must then come in by
   `rsync` from the PC, and `prefetch.sh` needs a rewrite.
5. **Probe again** if the first probe could not fetch Ollama. The section "Ollama as a user process"
   must show `ollama serve` answering and the GPU found in the serve log.
6. **Prefetch** on the login node: `bash hpc/prefetch.sh`, about 95 GB of Ollama models and 40 GB of
   Hugging Face files. It must end with `prefetch complete`. On a login node that kills long
   processes, run it in `tmux` and rerun it until it completes; finished downloads are skipped.
7. **Lint and dry run.** `bash hpc/lint.sh`, then `bash hpc/submit.sh --dry-run setup` and read the
   flags.
8. **Setup chain.** `bash hpc/submit.sh setup` submits three jobs. `offline-check` loads every
   embedding model from the cache with the network off (board step 6). `corpus` builds both
   datasets. `check-models` then sends the run's request to all six models on both datasets
   (ticket 08 on RepLiQA; MIRAGE for its own manifest digests).
9. **Close ticket 08.** The `check-models` log must end with "every model accepted the request,
   returned no reasoning and has a digest" for both datasets. Keep `hpc/logs/arena-check-models-<jobid>.out`
   and `hpc/logs/model_check-<dataset>-<jobid>.json` with the run notes, and tick the open box of ticket 08.
10. **Ticket 17.** `bash hpc/submit.sh 17` submits corpus, then 46 retrieval tasks, then exploration
    generation, then `verify`. The `verify` log is ticket 17's checklist. If `qwen3-0.6b` fails, the
    retrieve log names the fallback: run `python -m arena retrieve --dataset <d> --models gte-base
    --skip-bm25` as a job, then `bash hpc/submit.sh --from generate 17`.
11. **Ticket 18.** On the login node, after ticket 17 passes: `python -m arena annotate --make`, then
    one `annotate --make-rater NAME` per rater (docs/RUNNING-v2.md §3). Then
    `bash hpc/submit.sh 18`. It refuses to start until the label sample exists, because the sample is
    drawn before any judge runs. Raters label in the meantime. When every rater has finished, copy
    their sheets into `$ARENA_DATA_DIR/labels/` and run `python -m arena agreement` on the login node.
12. **Ticket 19.** `bash hpc/submit.sh 19` reads the outcome of step 11. `pass` judges with all three
    judges, `gemma4:12b alone` judges with gemma4:12b only, and any other outcome refuses to submit.
13. **Ticket 20.** `bash hpc/submit.sh 20-stop` writes `repliqa/stopping_rule.json`, the stability
    check (S0, S1, S2; reported, it decides nothing). Block 2 already ran in tickets 17 and 19. Finish
    with `bash hpc/submit.sh 20-final` (geometry, the notebook, verify).

## One command

`bash hpc/run.sh --dry-run`, then `bash hpc/run.sh`, run again after each chain and each human step.
Each call finds where the run stands and either submits the next chain through `submit.sh` or prints
the human step that comes first (`==== WAITING FOR YOU`) and stops. The order:

| step | kind | done when |
|---|---|---|
| setup | chain | every job COMPLETED |
| block 2 load check | chain `submit.sh block2-check` | COMPLETED; needs `prefetch.sh` run after the block was drawn |
| ticket 17 | chain | every job COMPLETED; before `run.sh` existed, ticket 17's check passing |
| label sample | human | `labels/annotation_key.csv` exists (`annotate --make`, `--make-rater NAME`) |
| ticket 18 judging | chain `submit.sh --until retest 18` | every job COMPLETED |
| raters, agreement | human | `labels/judge_validation.json` exists with outcome `pass` or `gemma4:12b alone` |
| ticket 18 verify | chain `submit.sh --from verify 18` | COMPLETED |
| requeue test | human | `run-state/requeue-test.passed` (`bash hpc/requeue_test.sh`) |
| prereg guard | human | `prereg.require_frozen()` passes (`git checkout -- arena/`) |
| ticket 19, stability check | chains | COMPLETED |
| ticket 20 | chains | COMPLETED; then `run.sh` prints the `tar` and `scp` for the results |

**A test run on the trial-run labels.** `python hpc/use_trial_labels.py TRIAL_DIR` writes the
author's 150 trial-run labels (RepLiQA, qwen3.5:9b) to `labels/` in the format of `annotate --make`,
with a `PROVISIONAL` marker, and counts how many of those answers this run reproduced. The label-sample
gate then passes and the run goes on as usual. For the final run, move `labels/` aside and make the
real sample.

Each chain's job ids go to `$ARENA_DATA_DIR/run-state/<chain>.jobs`, and `sacct` tells whether they
ran, so `run.sh` never submits a chain twice. A failed chain prints the failed stage and its log;
`bash hpc/run.sh --retry` then cancels the rest of the chain and resubmits from that stage.

**Requeue test.** `bash hpc/requeue_test.sh` keeps practice RepLiQA's verdicts in
`judgments.jsonl.before-requeue-test`, clears them, and re-judges under an 8-minute limit with the
signal 3 minutes before it, so the job stops, requeues itself and resumes a few times. A check job
waits on it with `afterok`, then confirms more than one start under one job id, a rising
`SLURM_RESTART_COUNT`, and every verdict back. `TEST_TIME` and `TEST_LEAD` override the limit and lead.

## While it runs

`squeue -u $USER` shows the chain, and `hpc/logs/arena-<stage>-<jobid>[_<task>].out` the progress.
`python -m arena status --dataset repliqa` counts generations and verdicts at any time.

- **Time limits.** Slurm signals a job `REQUEUE_SIGNAL_LEAD` seconds before its limit. The job then
  stops the running command, shuts Ollama down and requeues itself under the same job id, so later
  stages keep waiting on it. The rerun resumes. After `MAX_REQUEUES` restarts it fails instead.
- **A failed stage** leaves its dependents pending with `DependencyNeverSatisfied`. Cancel them
  (`scancel`), fix the cause, and resubmit from that stage, for example
  `bash hpc/submit.sh --from judge 19`. Every arena command resumes, so a resubmitted stage redoes
  only the missing units.
- **Models between stages.** A GPU job starts its own `ollama serve` on a free port of its node, runs
  `ollama stop` after each generator or judge, and shuts the server down on exit.
  `OLLAMA_MAX_LOADED_MODELS=1` evicts a model before the next one loads. `OLLAMA_NUM_PARALLEL=1`
  keeps one request at a time, as on the PC. `OLLAMA_NOPRUNE=1` stops a starting server from
  deleting blobs that another job is reading.
- **Offline.** Unless `COMPUTE_HAS_INTERNET=1`, jobs set `HF_HUB_OFFLINE`, `HF_DATASETS_OFFLINE` and
  `TRANSFORMERS_OFFLINE`. Every revision comes from `arena/config.py`, which the manifest also
  records. `prefetch_hf.py` compares each Ollama digest with any `manifest.json` already in the data
  directory and fails on a mismatch, since an Ollama tag can move.

## Size

| stage | per dataset | both datasets | job shape |
|---|---|---|---|
| retrieval | 22 embedding models + BM25 | 46 tasks | CPU array, one (dataset, model) per task |
| generate, ticket 17 | 150 × 25 × 3 = 11,250 | 22,500 | GPU array, one dataset per task |
| judge, ticket 18 | 11,250 × 3 = 33,750 | 67,500 | GPU array, one dataset per task |
| generate, ticket 19 | 850 × 25 × 3 = 63,750 | 127,500 | GPU array, one dataset per task |
| judge, ticket 19 | 63,750 × 2, plus llama3.3:70b where the two split | 255,000 plus the splits | GPU array, one dataset per task |
| **total** | | **150,000 generations, 322,500 verdicts plus the splits** | spec amendments §7.2 (1,000 queries since 2026-11-06) |

Measured on one H200 (2026-10-30). Ticket 17's 11,250 generations per dataset took 4.6 hours on
RepLiQA and 3.5 on MIRAGE, 1.5 and 1.1 s per generation over the three generators. The judges come
from the `check-models` timestamps: 60 requests per judge took gemma4:12b 36 to 56 s, llama3.3:70b
76 to 84 s and mistral-small3.2:24b 37 to 44 s, model loading included. That is 2.5 to 3.1 s per
generation for the three judges together, a small sample.

| stage | RepLiQA | MIRAGE | with `TIME_GPU` = 2 days |
|---|---|---|---|
| judge, ticket 18 | about 8 to 10 h | about 8 to 10 h | one job each |
| generate, ticket 19 | about 38 h | about 29 h | one job each, RepLiQA close to the limit |
| judge, ticket 19 | about 65 to 80 h | about 65 to 80 h | one or two requeues each |

Ticket 19 is the first stage that relies on a requeue at the time limit. The requeue test passed
on the cluster (section "What the cluster confirmed").

**Where arrays help.** Retrieval is one task per (dataset, model), because each model writes its own
`runs/<model>.jsonl` and cache file. Generation and judging are one task per dataset. Within a dataset,
every generator appends to the same `generations.jsonl` and every judge to the same
`judgments.jsonl`. Concurrent appends from separate nodes to one file can interleave on network file
systems, so one task per generator or per judge is not safe with arena as it is. It would be the
largest speed-up: judging would take about as long as llama3.3:70b alone, roughly 65 instead of
105 GPU hours per dataset (guess). It needs one output file per generator and per judge in arena.

## Decisions before the run

The practice run (`.scratch/practice-run/report.md`, 2026-10-22) ran every stage at toy scale and
left four decisions that change what the HPC run can do. Each needs a change in `arena/`, which this
folder does not touch.

1. **Retest (report B5): fixed 2026-10-30.** `annotate.retest` reads `<dataset>/annotation_key.csv`,
   but `annotate --make` writes `labels/annotation_key.csv`. `cmd_retest` in `cli.py` now reads the
   key from `labels/` and keeps the rows of its dataset, which changes no frozen file and moves no
   tag. `submit.sh 18` runs `retest` once per dataset.
2. **Block 2 (report Q1): drawn 2026-10-30, before ticket 19.** Its 8 models are `config.BLOCK_2`,
   and the tag moved to that commit (docs/analysis-plan.md, last section). Since 2026-11-06
   `roster()` includes them, so they run in tickets 17 and 19 with every other model.
   `submit.sh block2-check` loads each offline first; `prefetch.sh` fetches them.
3. **Retrieval on the GPU (report Q3): not needed.** `retrieve.py` hard-codes `device="cpu"`. On
   16 <cpu-partition> cores ticket 17 measured 1.6 s per chunk for Qwen3-Embedding-8B and 0.9 s for the 4B, so
   the slowest task (8B on MIRAGE's 36,864 chunks) takes about 16 hours, inside <cpu-partition>'s 2-day limit.
   A kill still restarts a model from chunk 0.
4. **The notebook (report Q5): filled 2026-10-30.** Sections 9 to 12 add judge validation (panel,
   per-judge, per-generator and human Krippendorff's α, α among the judges),
   the CKA heatmap
   (`fig_cka.pdf`), the replication prediction and the claims table. Each run writes its claims to
   `claims/<dataset>.<generator>.json`; the last run's table covers all six. The notebook is not
   frozen, so this changes no analysis.

Two smaller points. One output file per generator and per judge in arena would allow the per-model
arrays of the Size section. Report Q2 (one exploration query is not a trial-run query) needs a note,
not a change here.

Fixed by the practice run and relied on here: `retrieve` exits 1 when a model fails (B1), `score`
keeps the recorded digests without Ollama (B2), `agreement` writes real JSON booleans (B3),
`stopping-rule` is a command (B4), and `status` counts each verdict once (B6).

## What the cluster confirmed

the HPC cluster, tested 2026-10-23 to 2026-10-29: probe, install, prefetch, the setup chain,
ticket 17, and the practice test (job 47569527: every step passed in 22 minutes, except the expected
`retest` failure).

**Cluster facts.** The values are in `env.sh`.

- Account `<account>`. GPU jobs go to `<gpu-partition>`: one whole H200 (141 GB) per job, 7-day limit. `<mig-partition>`
  has only 33 GB MIG slices, too small for llama3.3:70b. CPU jobs go to `<cpu-partition>` (192 cores, 2-day limit).
- `JobRequeue=1`, so a job may requeue itself at its time limit.
- AlmaLinux 9. At first `python3.12` was on the path, but a system update around 2026-11-02 removed it
  (left: 3.9, too old for arena, and 3.14), which broke the venv built on it. The venv now comes from the
  module `Python/3.12.3` (`HPC_MODULES` in `env.sh`); every job loads it before activating the venv.
  `install.sh` builds the venv in 2.5 minutes, and the test suite passes (278 passed, 1 skipped).
- Home has a 25 GB quota. Scratch (`/scratch/$USER`) has 5 TB and 1M files, with no purge policy
  in the motd. The data of ticket 17 is 213 MB.
- Login and compute nodes both reach Hugging Face, GitHub, PyPI and the Ollama registry. Jobs still run
  offline on purpose, so every model and dataset comes from the prefetched cache.
- Ollama 0.34.4 runs as a user process on a GPU node, finds the H200 with its bundled CUDA runtime, and
  needs no CUDA module.

**Fixed in `hpc/` on the cluster.**

- Ollama's Linux asset is `.tar.zst` only, and the nodes have no `unzstd`. `install.sh` and the probe
  unpack it with Python's `zstandard` package.
- nomic's remote code loads its weights from the branch `main`, which a cache fetched by commit does not
  have. `prefetch_hf.py` points `refs/main` at the pinned revision; `offline-check` then loads all 22
  models.
- `prefetch.sh` turns offline mode off, since `load_env` turns it on inside any job.
- `submit.sh --dry-run` uses the venv's Python, not the system's 3.9.
- `MEM_RETRIEVE` is 128G: the offline check peaked at 41 GB.
- The probe finds `env.sh` and the installed Ollama when it runs as a spooled sbatch copy.

**Results.**

- `check-models` accepted all six models on both datasets, which closes ticket 08's HPC item.
- Ticket 17 passed `verify`: 23 retrieval runs and 11,250 exploration generations per dataset. A copy of
  its data is in `~/arena-data-ticket17.tar.gz` (74 MB).
- Retrieval speed on 16 <cpu-partition> cores: 1.6 s per chunk for Qwen3-Embedding-8B and 0.9 s for the 4B; all
  other models are much faster (decision 3 above).
- The practice test ran every stage of tickets 18 to 20 on the cluster: labels, judging with retry,
  agreement, the confirmation set behind the prereg guard, similarity, score, the stopping rule, a block
  2, geometry, and the notebook for every dataset and generator.

**Still open.**

- **B5** is fixed in `cli.py` (decision 1) and passed on the cluster: practice job 47595792 retested
  both datasets.
- **qwen3.5:9b's digest changed.** The registry now gives 56671c2ab938; the trial run used
  6488c96fa5fa. The run uses the new one and records it in the manifest. gemma4:12b is unchanged.
- **Requeue at the time limit: passed 2026-10-30** (`requeue_test.sh`, jobs 47597708 and 47597709).
  The work job started three times under one id, with restart counts 0, 1 and 2, and every
  verdict came back. The dependent job waited through both requeues. A requeued job goes back
  into the queue: the first restart waited almost two hours for an H200, so each requeue of
  ticket 19 can add hours.
- **Judge speed** comes from 60 `check-models` requests per judge. Ticket 18's `judgments.jsonl` will
  give the real figure before ticket 19.
