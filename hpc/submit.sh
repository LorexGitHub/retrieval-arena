#!/bin/bash
# Submit one ticket's chain of stage jobs, each depending on the one before (afterok).
#
#   hpc/submit.sh [--dry-run] [--from STAGE] [--until STAGE] TARGET [ARGS]
#
# TARGET    chain
#   setup       offline-check; corpus -> check-models                    (README steps 5-6, ticket 08)
#   block2-check    offline-check of block 2's models                     (before the stopping rule needs them)
#   17          corpus -> retrieve -> generate exploration -> verify      (ticket 17)
#   18          judge exploration -> retest -> verify                     (ticket 18, after annotate --make)
#   19          generate confirmation -> judge confirmation -> similarity -> score -> verify  (ticket 19)
#   20-stop     stopping rule                                             (ticket 20 step 1)
#   20-block2   retrieve block 2 -> generate -> judge -> similarity -> score   (ticket 20 step 2)
#   20-final    geometry -> notebook -> verify                            (ticket 20 steps 3-4)
#
# --dry-run prints every sbatch command with made-up job ids and submits nothing; it works on a PC
# with env.sh still unfilled. --from STAGE drops the stages before STAGE from the chain, e.g. after a
# failed job: every stage resumes, so resubmitting a finished one costs only its skip. --until STAGE
# drops the stages after STAGE. With RECORD_FILE set, each submitted stage appends "STAGE JOBID" to it
# (run.sh reads it).
set -euo pipefail

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=hpc/lib.sh
source "$HPC_DIR/lib.sh"

DRY_RUN=0
FROM=""
UNTIL=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --from) FROM="$2"; shift 2 ;;
    --until) UNTIL="$2"; shift 2 ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) break ;;
  esac
done
TARGET="${1:?usage: submit.sh [--dry-run] [--from STAGE] TARGET [ARGS]; see --help}"

load_env
if ((DRY_RUN)); then
  # the venv's Python if install.sh has run (a cluster's python3 can be older than arena needs)
  PY="$(command -v "$VENV_DIR/bin/python" || command -v "${PYTHON:-python3}" || command -v python3 || command -v python)"
  cd "$HPC_DIR/.."
else
  require_filled SLURM_ACCOUNT CPU_PARTITION GPU_PARTITION
  activate
  PY=python
  mkdir -p "$LOG_DIR"
fi

block2_keys() { "$PY" -c "from arena import config; print(','.join(s.key for s in config.BLOCK_2))"; }
all_keys() { "$PY" -c "from arena import config; print(','.join([config.BM25_KEY] + [s.key for s in config.roster()]))"; }

PREV=""
FAKE_ID=1000
STARTED=0
[[ -z "$FROM" ]] && STARTED=1
ENDED=0

# step STAGE RESOURCE_CLASS ARRAY [VAR=VALUE ...]: submit one stage after the previous one.
step() {
  local stage="$1" class="$2" array="$3"
  shift 3
  if ((!STARTED)); then
    if [[ "$stage" != "$FROM" ]]; then log "skip $stage (--from $FROM)"; return 0; fi
    STARTED=1
  fi
  if ((ENDED)); then log "skip $stage (--until $UNTIL)"; return 0; fi
  [[ "$stage" == "$UNTIL" ]] && ENDED=1
  local cmd=(sbatch --parsable "--job-name=arena-$stage")
  mapfile -t -O "${#cmd[@]}" cmd < <(slurm_common)
  mapfile -t -O "${#cmd[@]}" cmd < <(slurm_resources "$class")
  if [[ -n "$array" ]]; then
    cmd+=("--array=$array" "--output=$LOG_DIR/%x-%A_%a.out")
  else
    cmd+=("--output=$LOG_DIR/%x-%j.out")
  fi
  [[ -n "$PREV" ]] && cmd+=("--dependency=afterok:$PREV")
  # VAR=VALUE pairs go as script arguments: --export would split the comma lists of KEYS and JUDGES
  cmd+=("--export=ALL,HPC_DIR=$HPC_DIR" "$HPC_DIR/stage.sbatch" "$stage" "$@")
  local id
  if ((DRY_RUN)); then
    id=$((FAKE_ID++))
    printf '[%s] %s\n' "$id" "${cmd[*]}"
  else
    id="$("${cmd[@]}" | cut -d';' -f1)"
    log "submitted $stage as job $id${PREV:+ (after $PREV)}"
    [[ -n "${RECORD_FILE-}" ]] && printf '%s %s
' "$stage" "$id" >>"$RECORD_FILE"
  fi
  PREV="$id"
}

# Ticket preconditions, checked at submit time so a chain never waits in the queue for a human step.
# In a dry run a failed precondition is reported and the chain is still printed.
unmet() { if ((DRY_RUN)); then log "dry run, precondition unmet: $1" >&2; else die "$1"; fi; }
need_file() { [[ -f "$1" ]] || unmet "$1 is missing: $2"; }
need_frozen() {
  "$PY" -c "from arena import prereg; prereg.require_frozen()" || unmet "the analysis code is not frozen (ticket 16)"
}
main_judges() {
  "$PY" "$HPC_DIR/check_outputs.py" main-judges || { unmet "ticket 18 has no usable outcome yet"; config_judges; }
}
config_judges() { "$PY" -c "from arena import config; print(','.join(config.JUDGES))"; }

case "$TARGET" in
  setup)
    step offline-check check ""
    PREV=""   # the corpus does not wait for the model check
    step corpus cpu 0-1
    step check-models gpu-check ""
    ;;
  block2-check)
    step offline-check check "" "KEYS=$(block2_keys)"
    ;;
  17)
    keys="$(all_keys)"
    n=$(($(tr ',' '\n' <<<"$keys" | wc -l) * 2))
    step corpus cpu 0-1
    step retrieve retrieve "0-$((n - 1))%$RETRIEVE_ARRAY_LIMIT" "KEYS=$keys"
    step generate gpu-gen 0-1 QUERY_SET=exploration
    step verify cpu "" TICKET=17
    ;;
  18)
    need_file "$ARENA_DATA_DIR/labels/annotation_key.csv" "run python -m arena annotate --make first (README step 9)"
    step judge gpu-judge 0-1 QUERY_SET=exploration
    step retest gpu-judge 0-1   # the label key spans both datasets
    step verify cpu "" TICKET=18
    ;;
  19)
    need_frozen
    judges="$(main_judges)"
    log "main-run judges: $judges"
    step generate gpu-gen 0-1 QUERY_SET=confirmation
    step judge gpu-judge 0-1 QUERY_SET=confirmation "JUDGES=$judges"
    step similarity cpu-long 0-1 QUERY_SET=all
    step score cpu 0-1
    step verify cpu "" TICKET=19
    ;;
  20-stop)
    step stopping-rule cpu ""
    ;;
  20-block2)
    keys="$(block2_keys)"
    n=$(($(tr ',' '\n' <<<"$keys" | wc -l) * 2))
    judges="$(main_judges)"
    step retrieve retrieve "0-$((n - 1))%$RETRIEVE_ARRAY_LIMIT" "KEYS=$keys"
    step generate gpu-gen 0-1 QUERY_SET=all
    step judge gpu-judge 0-1 QUERY_SET=all "JUDGES=$judges"
    step similarity cpu-long 0-1 QUERY_SET=all
    step score cpu 0-1
    step verify cpu "" TICKET=19
    ;;
  20-final)
    step geometry cpu 0-1
    step notebook cpu ""
    step verify cpu "" TICKET=20
    ;;
  *) die "unknown target $TARGET; see --help" ;;
esac
((STARTED)) || die "--from $FROM names no stage of $TARGET"
[[ -z "$UNTIL" ]] || ((ENDED)) || die "--until $UNTIL names no stage of $TARGET"
