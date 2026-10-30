#!/bin/bash
# The whole run from one command. Each call finds where the run stands, submits the next chain of jobs
# through submit.sh, or names the human step that comes first and stops. Run it again after each chain
# and each human step; it never submits a chain twice.
#
#   bash hpc/run.sh --dry-run          what the next call would do; submits nothing
#   bash hpc/run.sh                    do it
#   bash hpc/run.sh --retry            resubmit a failed chain from its failed stage (after a look at the log)
#   bash hpc/run.sh --block2 KEYS      record the block-2 keys, once the stopping rule says "run block 2"
#
# Order: setup, ticket 17, the label sample (human), ticket 18 judging, raters and agreement (human),
# ticket 18 verify, the requeue test, ticket 19, the stopping rule, block 2 if needed (human), ticket 20.
# Each chain's job ids are kept in $ARENA_DATA_DIR/run-state/<chain>.jobs; sacct tells whether it ran.
set -euo pipefail

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=hpc/lib.sh
source "$HPC_DIR/lib.sh"
load_env
activate

DRY_RUN=0
RETRY=0
case "${1-}" in
  --dry-run) DRY_RUN=1 ;;
  --retry) RETRY=1 ;;
  --block2)
    mkdir -p "$ARENA_DATA_DIR/run-state"
    echo "${2:?--block2 needs the comma-separated keys, as config.py names them}" >"$ARENA_DATA_DIR/run-state/block2.keys"
    log "recorded the block-2 keys $2; run bash hpc/run.sh --dry-run next"
    exit 0 ;;
  -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
  "") ;;
  *) die "unknown option $1; see --help" ;;
esac

STATE="$ARENA_DATA_DIR/run-state"
LABELS="$ARENA_DATA_DIR/labels"
mkdir -p "$STATE"

# Stop here and tell the human what comes next.
gate() {
  printf '\n==== WAITING FOR YOU: %s\n' "$1"
  shift
  printf '  %s\n' "$@"
  printf '\nThen run bash hpc/run.sh --dry-run again.\n'
  exit 0
}

# chain_state NAME: none | running | failed | done, from the job ids submit.sh recorded and sacct.
chain_state() {
  local name="$1" jobs="$STATE/$1.jobs"
  if [[ -f "$STATE/$name.done" ]]; then echo "done"; return; fi
  if [[ ! -s "$jobs" ]]; then echo none; return; fi
  local ids states s active=0 bad=0
  ids="$(cut -d' ' -f2 "$jobs" | paste -sd,)"
  states="$(sacct -X -n -P -o State -j "$ids" | awk '{print $1}')"
  for s in $states; do
    case "$s" in
      COMPLETED) ;;
      PENDING|RUNNING|REQUEUED|REQUEUE_HOLD|REQUEUE_FED|CONFIGURING|COMPLETING|SUSPENDED|RESIZING|SIGNALING|STAGE_OUT) active=1 ;;
      *) bad=1 ;;
    esac
  done
  if ((bad)); then echo failed
  elif ((active)) || [[ -z "$states" ]]; then echo running
  else touch "$STATE/$name.done"; echo "done"
  fi
}

# The first recorded stage that did not complete, and its job id.
failed_stage() {
  local stage id
  while read -r stage id; do
    if sacct -X -n -P -o State -j "$id" | awk '{print $1}' | grep -qv '^COMPLETED$'; then
      echo "$stage $id"; return
    fi
  done <"$STATE/$1.jobs"
}

# chain NAME SUBMIT_ARGS...: returns when the chain is done; otherwise submits it or reports and exits.
chain() {
  local name="$1"
  shift
  local state
  state="$(chain_state "$name")"
  case "$state" in
    done) log "done: $name"; return 0 ;;
    running)
      log "running: $name"
      squeue --me -o '%.10i %.24j %.9T %.11M %R' | sed 's/^/  /'
      printf '\nRun bash hpc/run.sh --dry-run again when these jobs have left the queue.\n'
      exit 0 ;;
    failed)
      local stage id
      read -r stage id <<<"$(failed_stage "$name")"
      if ((!RETRY)); then
        printf '\n==== FAILED: %s, stage %s (job %s)\n' "$name" "$stage" "$id"
        printf '  log: %s\n' "$(find "$LOG_DIR" -name "arena-$stage-$id*.out" | paste -sd' ')"
        printf '  after a fix: bash hpc/run.sh --retry   (cancels the waiting rest of the chain, resubmits from %s)\n' "$stage"
        exit 1
      fi
      log "retry: $name from $stage"
      if ((!DRY_RUN)); then
        # shellcheck disable=SC2046  # one job id per word
        scancel $(cut -d' ' -f2 "$STATE/$name.jobs" | paste -sd' ') 2>/dev/null || true
        mv "$STATE/$name.jobs" "$STATE/$name.jobs.failed-$id"
      fi
      submit "$name" --from "$stage" "$@" ;;
    none) submit "$name" "$@" ;;
  esac
  exit 0
}

submit() {
  local name="$1"
  shift
  if ((DRY_RUN)); then
    log "would submit chain $name: hpc/submit.sh $*"
    bash "$HPC_DIR/submit.sh" --dry-run "$@"
  else
    log "submitting chain $name: hpc/submit.sh $*"
    RECORD_FILE="$STATE/$name.jobs" bash "$HPC_DIR/submit.sh" "$@"
    printf '\nRun bash hpc/run.sh --dry-run again when these jobs have left the queue.\n'
  fi
}

# Tickets 17 and the setup ran before this script existed: their checks stand in for the job records.
if [[ ! -f "$STATE/17.done" && ! -f "$STATE/17.jobs" ]] &&
   python "$HPC_DIR/check_outputs.py" ticket --ticket 17 >/dev/null 2>&1; then
  touch "$STATE/setup.done" "$STATE/17.done"
fi

chain setup setup
chain 17 17

[[ -f "$LABELS/annotation_key.csv" ]] || gate "ticket 18 needs the label sample, drawn before any judge runs" \
  "python -m arena annotate --make" \
  "python -m arena annotate --make-rater NAME      (once per further rater; docs/RUNNING-v2.md §3)" \
  "Raters label while ticket 18 judges; the sheets are in $LABELS."

chain 18-judge --until retest 18

[[ -f "$LABELS/judge_validation.json" ]] || gate "ticket 18 needs the raters' labels and the agreement" \
  "1. Copy every filled rater sheet into $LABELS/ (same file names)." \
  "2. python -m arena agreement" \
  "The outcome decides ticket 19's judges (spec amendments §1.3)."
judges="$(python "$HPC_DIR/check_outputs.py" main-judges 2>&1)" || gate "the agreement outcome stops the main run" \
  "$judges" "See spec amendments §1.3 for the next step."
log "agreement outcome: ticket 19 judges with $judges"

chain 18-verify --from verify 18

[[ -f "$STATE/requeue-test.passed" ]] || gate "ticket 19 runs past the 2-day limit and needs the self-requeue" \
  "bash hpc/requeue_test.sh --dry-run, then bash hpc/requeue_test.sh" \
  "It must end with 'requeue test passed' in hpc/logs/arena-requeue-check-<jobid>.out."

python -c "from arena import prereg; prereg.require_frozen()" 2>/dev/null || gate "the analysis code is not frozen" \
  "git checkout -- arena/      (a copy from Windows carries CRLF line endings)" \
  "python -c \"from arena import prereg; prereg.require_frozen(); print('frozen: ok')\""

chain 19 19
chain 20-stop 20-stop

decision="$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['decision'])" "$ARENA_DATA_DIR/repliqa/stopping_rule.json")"
log "stopping rule: $decision"
if [[ "$decision" == "run block 2" ]]; then
  [[ -f "$STATE/block2.keys" ]] || gate "the stopping rule says run block 2" \
    "1. Add block 2's models to arena/config.py and move the prereg-analysis tag (practice report Q1)." \
    "2. bash hpc/run.sh --block2 KEY1,KEY2,...     (the keys as config.py names them)"
  chain 20-block2 20-block2 "$(cat "$STATE/block2.keys")"
fi

chain 20-final 20-final

gate "the run is complete; copy the results to the PC" \
  "tar czf ~/arena-results.tar.gz --exclude=cache -C $(dirname "$ARENA_DATA_DIR") $(basename "$ARENA_DATA_DIR")" \
  "On the PC: scp CLUSTER-ADDRESS:arena-results.tar.gz .   (replace CLUSTER-ADDRESS with your login)"
