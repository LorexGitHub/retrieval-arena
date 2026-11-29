# shellcheck shell=bash
# shellcheck disable=SC2034  # every value here is read by the files that source this one
# Every cluster-specific value of the HPC run, and nothing else. Copy this file to env.sh and fill in
# each __FILL__ from the output of probe.sbatch (README.md, step 2). Every other file in hpc/ sources this one.
# lib.sh refuses to submit or run a job while a value it needs still reads __FILL__.

# ---------------------------------------------------------------- Slurm account and partitions
SLURM_ACCOUNT="__FILL__"            # sacctmgr show assoc user=$USER; empty string if the cluster needs none
CPU_PARTITION="__FILL__"            # corpus, retrieval, similarity, score, geometry, notebook
GPU_PARTITION="__FILL__"            # check-models, generate, judge, retest
GPU_GRES_GEN="__FILL__"             # e.g. gpu:a100:1; granite4.1:30b needs about 22 GB of VRAM
GPU_GRES_JUDGE="__FILL__"           # llama3.3:70b needs about 48 GB: one 80 GB card, or gpu:2 with 40-48 GB cards
SLURM_QOS=""                        # leave empty unless the probe shows a QOS is required
SLURM_EXTRA=""                      # any further sbatch flags, e.g. "--constraint=a100"

# ---------------------------------------------------------------- time limits (HH:MM:SS or D-HH:MM:SS)
# Every stage resumes, and a job that reaches its limit requeues itself (lib.sh), so a limit below
# the stage's run time costs restarts, not results. Set each to the partition's maximum.
TIME_CPU_SHORT="04:00:00"           # corpus, similarity, score, geometry, stopping rule, verify
# One embedding model on one dataset, on the CPU. It must cover a full corpus encoding: retrieve keeps
# no checkpoint inside a model, so a requeued task starts that model from chunk 0 (practice report §6).
TIME_RETRIEVE="2-00:00:00"
TIME_GPU="2-00:00:00"               # generate, judge
TIME_CHECK="02:00:00"               # probe, check-models, offline-check
MAX_REQUEUES=10                     # a stage that needs more restarts than this stops and asks for a look
REQUEUE_SIGNAL_LEAD=600             # seconds before the limit at which a job saves state and requeues

# ---------------------------------------------------------------- job sizes
CPUS_CPU=16                         # threads for torch and BM25 on CPU stages
MEM_CPU="32G"
CPUS_RETRIEVE=32
MEM_RETRIEVE="128G"                 # offline-check peaked at 41 GB; Qwen3-Embedding-8B encoding needs headroom
RETRIEVE_ARRAY_LIMIT=8              # at most this many retrieval tasks at once (the %N of --array)
CPUS_GPU=8
MEM_GPU="64G"

# ---------------------------------------------------------------- modules
# Space-separated, loaded in order by every job and by install.sh, e.g. "python/3.12.4".
# Ollama brings its own CUDA runtime, so a CUDA module matters only if the probe shows Ollama needs one.
HPC_MODULES="__FILL__"
PYTHON="python3"                    # a Python 3.12, once HPC_MODULES is loaded

# ---------------------------------------------------------------- paths
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # the clone this hpc/ sits in, with tags (prereg-analysis)
SCRATCH_DIR="__FILL__"              # large storage without a purge policy; home quotas are usually too small
VENV_DIR="$SCRATCH_DIR/arena-venv"
# The run's results. Put them on storage that is not purged; scratch is fine only if the probe
# shows no purge policy, since a purge would delete generations and verdicts.
# Start each run in a fresh directory: run.sh would read an earlier run's files as done.
ARENA_DATA_DIR="$SCRATCH_DIR/arena-data-main"   # copy the results home after each ticket
ARENA_CACHE_DIR="$SCRATCH_DIR/arena-cache"   # corpus vectors per embedding model, regenerable
HF_HOME="$SCRATCH_DIR/hf"           # about 40 GB: 22 embedding models, the similarity model, two datasets
OLLAMA_DIR="$SCRATCH_DIR/ollama"    # the user-space Ollama install
OLLAMA_MODELS="$SCRATCH_DIR/ollama-models"   # about 95 GB: three generators and three judges
LOG_DIR="$REPO_DIR/hpc/logs"

# ---------------------------------------------------------------- Ollama
OLLAMA_VERSION="0.34.4"             # the version of the practice run on the PC; change only on purpose
# Set to 1 if the probe shows compute nodes reach the internet; jobs then skip HF offline mode.
COMPUTE_HAS_INTERNET=0
