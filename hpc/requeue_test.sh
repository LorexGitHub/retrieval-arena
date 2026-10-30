#!/bin/bash
# Test the self-requeue at the time limit before ticket 19 relies on it (README, Size section).
#
#   bash hpc/requeue_test.sh [--dry-run]       (on the login node, from the clone's root)
#
# Clears practice RepLiQA's verdicts (kept as judgments.jsonl.before-requeue-test) and submits two jobs:
#   work   re-judges them under a TEST_TIME limit (default 8 min) with the USR1 signal TEST_LEAD seconds
#          before it (default 180), so the job must stop, requeue itself under the same id and resume,
#          likely two or three times;
#   check  waits on work with afterok, then compares the verdicts with the backup. On a pass it writes
#          $ARENA_DATA_DIR/run-state/requeue-test.passed, which run.sh asks for before ticket 19.
# Needs the practice data of hpc/practice.sbatch. Touches nothing of the real run's data.
set -euo pipefail

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=hpc/lib.sh
source "$HPC_DIR/lib.sh"
load_env

DRY_RUN=0
[[ "${1-}" == --dry-run ]] && DRY_RUN=1
TEST_TIME="${TEST_TIME:-00:08:00}"
TEST_LEAD="${TEST_LEAD:-180}"

JUDGMENTS="$REPO_DIR/data/practice/repliqa/judgments.jsonl"
BACKUP="$JUDGMENTS.before-requeue-test"
[[ -f "$REPO_DIR/data/practice/HPC_TEST" ]] || die "no practice data from hpc/practice.sbatch in data/practice"
[[ -f "$JUDGMENTS" || -f "$BACKUP" ]] || die "no practice verdicts at $JUDGMENTS"

account=()
[[ -n "$SLURM_ACCOUNT" ]] && account=("--account=$SLURM_ACCOUNT")
work=(sbatch --parsable --job-name=arena-requeue-test "${account[@]}" --requeue "--signal=B:USR1@$TEST_LEAD"
      "--partition=$GPU_PARTITION" "--gres=$GPU_GRES_JUDGE" "--cpus-per-task=$CPUS_GPU" "--mem=$MEM_GPU"
      "--time=$TEST_TIME" "--output=$LOG_DIR/%x-%j.out" "--export=ALL,HPC_DIR=$HPC_DIR,MODE=work")
check=(sbatch --parsable --job-name=arena-requeue-check "${account[@]}" "--partition=$CPU_PARTITION"
       --cpus-per-task=2 --mem=8G --time=00:15:00 "--output=$LOG_DIR/%x-%j.out"
       "--export=ALL,HPC_DIR=$HPC_DIR,MODE=check")
SCRIPT="$HPC_DIR/requeue_test.sbatch"

if ((DRY_RUN)); then
  log "dry run: would keep the verdicts of before the test in ${BACKUP#"$REPO_DIR"/}, clear $(basename "$JUDGMENTS"), then submit:"
  printf '[1000] %s %s\n' "${work[*]}" "$SCRIPT"
  printf '[1001] %s --dependency=afterok:1000 %s\n' "${check[*]}" "$SCRIPT"
  exit 0
fi

mkdir -p "$LOG_DIR"
# the backup is the record of before the first test; a repeated test clears the verdicts again
if [[ ! -f "$BACKUP" ]]; then mv "$JUDGMENTS" "$BACKUP"; fi
: >"$JUDGMENTS"
rm -f "$LOG_DIR/requeue-test-starts.tsv" "$ARENA_DATA_DIR/run-state/requeue-test.passed"
log "kept $(wc -l <"$BACKUP") verdicts in ${BACKUP#"$REPO_DIR"/}; cleared ${JUDGMENTS#"$REPO_DIR"/}"

id="$("${work[@]}" "$SCRIPT" | cut -d';' -f1)"
log "submitted the work job as $id (limit $TEST_TIME, signal ${TEST_LEAD}s before)"
cid="$("${check[@]}" "--dependency=afterok:$id" "$SCRIPT" | cut -d';' -f1)"
log "submitted the check job as $cid (after $id)"
log "watch: squeue --me     results: tail hpc/logs/arena-requeue-check-$cid.out"
