# shellcheck shell=bash
# Functions shared by stage.sbatch, submit.sh, install.sh and prefetch.sh. Source after setting HPC_DIR.

# shellcheck disable=SC2034  # stage.sbatch maps the array index to a dataset
DATASETS=(repliqa mirage)
CHILD=""

log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

# Fail while any named variable still holds the env.sh placeholder.
require_filled() {
  local v missing=()
  for v in "$@"; do
    [[ "${!v-}" == *__FILL__* ]] && missing+=("$v")
  done
  ((${#missing[@]} == 0)) || die "fill in hpc/env.sh first: ${missing[*]}"
}

load_env() {
  [[ -f "$HPC_DIR/env.sh" ]] || die "copy hpc/env.example.sh to hpc/env.sh and fill it in first"
  # shellcheck source=hpc/env.sh
  source "$HPC_DIR/env.sh"
  export ARENA_DATA_DIR ARENA_CACHE_DIR HF_HOME OLLAMA_MODELS
  export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
  if [[ "${COMPUTE_HAS_INTERNET:-0}" != 1 && -n "${SLURM_JOB_ID-}" ]]; then
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  fi
  export OLLAMA_NOPRUNE=1            # a starting server must not delete blobs another job is using
  export OLLAMA_NUM_PARALLEL=1       # one request at a time, as on the PC: batching could change outputs
  export OLLAMA_MAX_LOADED_MODELS=1  # a new model evicts the last one instead of sharing VRAM
  OLLAMA_BIN="$OLLAMA_DIR/bin/ollama"
}

load_modules() {
  [[ -n "$HPC_MODULES" ]] || return 0
  command -v module >/dev/null 2>&1 || die "HPC_MODULES is set, but this shell has no module command"
  local m
  for m in $HPC_MODULES; do module load "$m" || die "module load $m failed"; done
}

activate() {
  require_filled HPC_MODULES REPO_DIR SCRATCH_DIR ARENA_DATA_DIR
  load_modules
  # shellcheck source=/dev/null
  source "$VENV_DIR/bin/activate" || die "no venv at $VENV_DIR: run hpc/install.sh on the login node"
  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
  cd "$REPO_DIR" || die "no repo at $REPO_DIR"
}

config_list() { python -c "from arena import config; print(*config.$1, sep='\n')"; }

# ---------------------------------------------------------------- Ollama as a user process

free_port() { python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }

ollama_start() {
  [[ -x "$OLLAMA_BIN" ]] || die "no Ollama at $OLLAMA_BIN: run hpc/install.sh"
  local port
  port=$(free_port)
  export OLLAMA_HOST="127.0.0.1:$port" OLLAMA_URL="http://127.0.0.1:$port"
  OLLAMA_LOG="$LOG_DIR/ollama-${SLURM_JOB_ID:-login}-${SLURM_ARRAY_TASK_ID:-0}.log"
  "$OLLAMA_BIN" serve >"$OLLAMA_LOG" 2>&1 &
  OLLAMA_PID=$!
  trap ollama_shutdown EXIT
  local i
  for i in $(seq 1 120); do
    if curl -sf "$OLLAMA_URL/api/version" >/dev/null; then
      log "ollama $("$OLLAMA_BIN" --version 2>&1 | tail -1) serving at $OLLAMA_URL (log $OLLAMA_LOG)"
      grep -iE 'inference compute|no compatible GPUs' "$OLLAMA_LOG" | tail -n 4 || true
      return 0
    fi
    kill -0 "$OLLAMA_PID" 2>/dev/null || break
    sleep 1
  done
  tail -n 30 "$OLLAMA_LOG" >&2
  die "ollama serve did not come up (attempt $i)"
}

ollama_stop_model() {
  log "stopping model $1"
  "$OLLAMA_BIN" stop "$1" || log "ollama stop $1 failed (model was not loaded?)"
}

ollama_shutdown() {
  [[ -n "${OLLAMA_PID-}" ]] || return 0
  kill "$OLLAMA_PID" 2>/dev/null && wait "$OLLAMA_PID" 2>/dev/null || true
  OLLAMA_PID=""
}

# ---------------------------------------------------------------- time limit: save state and requeue

# Run a command in the background so the USR1 that Slurm sends REQUEUE_SIGNAL_LEAD seconds before the
# limit reaches the trap at once. Every arena command appends per finished unit, so stopping it loses at
# most the unit in flight, and the requeued job resumes. Requeueing keeps the job id, so afterok
# dependencies of later stages still hold.
run() {
  log "+ $*"
  "$@" &
  CHILD=$!
  local rc=0
  wait "$CHILD" || rc=$?
  CHILD=""
  return "$rc"
}

on_time_limit() {
  log "time limit in ${REQUEUE_SIGNAL_LEAD}s: stopping the running command"
  if [[ -n "$CHILD" ]]; then kill -TERM "$CHILD" 2>/dev/null || true; wait "$CHILD" 2>/dev/null || true; fi
  ollama_shutdown
  local count=${SLURM_RESTART_COUNT:-0} ref="$SLURM_JOB_ID"
  [[ -n "${SLURM_ARRAY_JOB_ID-}" ]] && ref="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  if ((count < MAX_REQUEUES)); then
    log "requeue $ref (restart $((count + 1)) of at most $MAX_REQUEUES)"
    scontrol requeue "$ref"
    exit 0
  fi
  die "$ref reached MAX_REQUEUES=$MAX_REQUEUES without finishing; look at the log, then resubmit"
}

# ---------------------------------------------------------------- sbatch flags per resource class

slurm_common() {
  local f=(--requeue "--signal=B:USR1@$REQUEUE_SIGNAL_LEAD")
  [[ -n "$SLURM_ACCOUNT" ]] && f+=("--account=$SLURM_ACCOUNT")
  [[ -n "$SLURM_QOS" ]] && f+=("--qos=$SLURM_QOS")
  # shellcheck disable=SC2206  # SLURM_EXTRA holds several flags on purpose
  [[ -n "$SLURM_EXTRA" ]] && f+=($SLURM_EXTRA)
  printf '%s\n' "${f[@]}"
}

slurm_resources() {
  case "$1" in
    cpu) printf '%s\n' "--partition=$CPU_PARTITION" "--cpus-per-task=$CPUS_CPU" "--mem=$MEM_CPU" "--time=$TIME_CPU_SHORT" ;;
    cpu-long) printf '%s\n' "--partition=$CPU_PARTITION" "--cpus-per-task=$CPUS_CPU" "--mem=$MEM_CPU" "--time=$TIME_RETRIEVE" ;;
    retrieve) printf '%s\n' "--partition=$CPU_PARTITION" "--cpus-per-task=$CPUS_RETRIEVE" "--mem=$MEM_RETRIEVE" "--time=$TIME_RETRIEVE" ;;
    check) printf '%s\n' "--partition=$CPU_PARTITION" "--cpus-per-task=$CPUS_CPU" "--mem=$MEM_RETRIEVE" "--time=$TIME_CHECK" ;;
    gpu-gen) printf '%s\n' "--partition=$GPU_PARTITION" "--gres=$GPU_GRES_GEN" "--cpus-per-task=$CPUS_GPU" "--mem=$MEM_GPU" "--time=$TIME_GPU" ;;
    gpu-judge) printf '%s\n' "--partition=$GPU_PARTITION" "--gres=$GPU_GRES_JUDGE" "--cpus-per-task=$CPUS_GPU" "--mem=$MEM_GPU" "--time=$TIME_GPU" ;;
    gpu-check) printf '%s\n' "--partition=$GPU_PARTITION" "--gres=$GPU_GRES_JUDGE" "--cpus-per-task=$CPUS_GPU" "--mem=$MEM_GPU" "--time=$TIME_CHECK" ;;
    *) die "unknown resource class $1" ;;
  esac
}
