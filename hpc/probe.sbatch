#!/bin/bash
#SBATCH --job-name=arena-probe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=arena-probe-%j.out
# The first job on access day: what the cluster offers, for filling in env.sh. Needs no env.sh value.
# Submit from the clone's root, naming the partition (and account) by hand:
#   sbatch -p <gpu-partition> [-A <account>] hpc/probe.sbatch
# Every section prints and moves on; nothing here fails the job. Run it a second time after install.sh
# to test Ollama on a GPU node, or let it fetch Ollama into the job's temp dir if the node has internet.
set -uo pipefail

section() { printf '\n===== %s\n' "$*"; }
try() { printf '$ %s\n' "$*"; timeout 120 "$@" 2>&1 | head -n "${LINES_MAX:-80}"; }

# beside this file when run as `bash hpc/probe.sbatch`; sbatch runs a spooled copy, so then the submit dir
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$HPC_DIR/env.example.sh" ]] || HPC_DIR="${SLURM_SUBMIT_DIR:-$PWD}/hpc"
OLLAMA_VERSION=0.34.4
OLLAMA_DIR=""
SCRATCH_DIR=""
# shellcheck source=hpc/env.sh
[[ -f "$HPC_DIR/env.sh" ]] && source "$HPC_DIR/env.sh"
[[ "$SCRATCH_DIR" == *__FILL__* ]] && SCRATCH_DIR=""
[[ "$OLLAMA_DIR" == *__FILL__* ]] && OLLAMA_DIR=""

section "node and job"
try hostname
try uname -a
try cat /etc/os-release
echo "job $SLURM_JOB_ID on partition ${SLURM_JOB_PARTITION-?}, account ${SLURM_JOB_ACCOUNT-?}, cpus ${SLURM_CPUS_PER_TASK-?}"
echo "TMPDIR=${TMPDIR-unset} HOME=$HOME"
env | grep -iE '^(scratch|work|project|data|tmp|local)[a-z_]*=' | sort
try nproc
try free -g

section "Slurm: partitions, limits, my associations"
LINES_MAX=60 try sinfo -o "%P %a %l %D %c %m %G %f"
try sacctmgr -nP show assoc user="$USER" format=account,partition,qos,maxwall,grptres
try sacctmgr -nP show qos format=name,maxwall,maxtrespu,maxjobspu,maxsubmitpu
try scontrol show config | grep -iE 'RequeueExit|JobRequeue|MaxArraySize|MaxJobCount|PreemptMode|KillWait'
echo "requeue support: a job can call scontrol requeue on itself if JobRequeue=1 or --requeue is allowed"

section "GPUs"
try nvidia-smi
try nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv
LINES_MAX=40 try sinfo -o "%P %G %N" -h

section "modules"
if command -v module >/dev/null 2>&1; then
  LINES_MAX=400 try bash -lc 'module -t avail 2>&1'
  for m in python cuda cudnn gcc anaconda miniconda mamba git zstd; do
    LINES_MAX=20 try bash -lc "module -t spider $m 2>&1 || module -t avail $m 2>&1"
  done
else
  echo "no module command"
fi

section "Python and CUDA toolchain on the default PATH"
for p in python3 python3.12 python3.11 python; do command -v "$p" >/dev/null && try "$p" --version; done
try nvcc --version
try git --version
try curl --version
for t in zstd unzstd tar jupyter shellcheck; do printf '%-10s %s\n' "$t" "$(command -v "$t" || echo missing)"; done

section "disk: quotas and free space"
for d in "$HOME" "${SCRATCH_DIR:-}" "${SCRATCH-}" "${WORK-}" "${PROJECT-}" "${TMPDIR-}" /scratch /work /tmp; do
  [[ -n "$d" && -d "$d" ]] && try df -h "$d"
done
try quota -s
command -v lfs >/dev/null && for d in "$HOME" /scratch "${SCRATCH-}"; do [[ -n "$d" && -d "$d" ]] && try lfs quota -hu "$USER" "$d"; done
command -v mmlsquota >/dev/null && try mmlsquota --block-size auto
for q in myquota showquota quota_info; do command -v "$q" >/dev/null && try "$q"; done
echo "look for a purge policy on scratch in the cluster docs or motd:"
try cat /etc/motd

section "internet from the compute node"
env | grep -iE '^(https?|no)_proxy=' || echo "no proxy variables"
for url in https://huggingface.co https://cdn-lfs.huggingface.co https://registry.ollama.ai/v2/ \
           https://github.com https://objects.githubusercontent.com https://pypi.org/simple/pip/; do
  code=$(curl -s -o /dev/null -m 15 -w '%{http_code}' "$url")
  printf '%-45s %s\n' "$url" "${code:-no answer}"
done

section "Ollama as a user process on this GPU node"
OLLAMA_BIN=""
[[ -n "$OLLAMA_DIR" && -x "$OLLAMA_DIR/bin/ollama" ]] && OLLAMA_BIN="$OLLAMA_DIR/bin/ollama"
WORK_DIR="${TMPDIR:-/tmp}/arena-probe-$SLURM_JOB_ID"
UNZST_PY='import sys, tarfile, zstandard
with open(sys.argv[1], "rb") as f:
    tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(f), mode="r|").extractall(sys.argv[2])'
mkdir -p "$WORK_DIR"
if [[ -z "$OLLAMA_BIN" ]]; then
  echo "no install at \$OLLAMA_DIR; trying to fetch Ollama $OLLAMA_VERSION into $WORK_DIR"
  base="https://github.com/ollama/ollama/releases/download/v$OLLAMA_VERSION"
  for asset in ollama-linux-amd64.tar.zst ollama-linux-amd64.tgz; do
    if curl -fsSL -m 600 -o "$WORK_DIR/$asset" "$base/$asset"; then
      case "$asset" in
        *.zst) if command -v unzstd >/dev/null 2>&1; then
                 tar --use-compress-program=unzstd -xf "$WORK_DIR/$asset" -C "$WORK_DIR"
               else  # no zstd on the node: Python's zstandard package, installed into the probe's temp folder
                 python3 -m pip install -q --target "$WORK_DIR/py" zstandard &&
                   PYTHONPATH="$WORK_DIR/py" python3 -c "$UNZST_PY" "$WORK_DIR/$asset" "$WORK_DIR"
               fi ;;
        *) tar -xzf "$WORK_DIR/$asset" -C "$WORK_DIR" ;;
      esac && OLLAMA_BIN="$WORK_DIR/bin/ollama" && break
    fi
  done
fi
if [[ -x "$OLLAMA_BIN" ]]; then
  port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  export OLLAMA_HOST="127.0.0.1:$port" OLLAMA_MODELS="$WORK_DIR/models" OLLAMA_NOPRUNE=1
  "$OLLAMA_BIN" serve >"$WORK_DIR/serve.log" 2>&1 &
  pid=$!
  for _ in $(seq 1 60); do curl -sf "http://$OLLAMA_HOST/api/version" >/dev/null && break; sleep 1; done
  try curl -s "http://$OLLAMA_HOST/api/version"
  echo "--- serve log (GPU discovery):"
  grep -iE 'inference compute|cuda|gpu|error' "$WORK_DIR/serve.log" | head -n 30
  echo "--- a tiny model on the GPU (needs the registry; skipped without internet):"
  if "$OLLAMA_BIN" pull qwen3:0.6b >/dev/null 2>&1; then
    try "$OLLAMA_BIN" run qwen3:0.6b --think=false "Say OK."
    try "$OLLAMA_BIN" ps
  else
    echo "pull failed: no registry access from this node"
  fi
  kill "$pid"
else
  echo "no Ollama binary: run hpc/install.sh on the login node, then submit this probe again"
fi
rm -rf "$WORK_DIR"

section "done"
