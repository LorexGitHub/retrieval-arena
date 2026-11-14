#!/bin/bash
#SBATCH --job-name=arena-requeue-test
# The job of requeue_test.sh; submit through that script, which sets the short time limit and MODE.
#   MODE=work   re-judges practice RepLiQA with lib.sh's run and on_time_limit, exactly as stage.sbatch
#               does, so Slurm signals it before the limit, it requeues itself and resumes.
#   MODE=check  runs after the work job (afterok) and compares the verdicts with the ones before the test.
set -euo pipefail

: "${HPC_DIR:?submit through hpc/requeue_test.sh}"
# shellcheck source=hpc/lib.sh
source "$HPC_DIR/lib.sh"
load_env
activate

STARTS="$LOG_DIR/requeue-test-starts.tsv"
JUDGMENTS="$REPO_DIR/data/practice/repliqa/judgments.jsonl"
BACKUP="$JUDGMENTS.before-requeue-test"

case "${MODE:?}" in
  work)
    trap on_time_limit USR1
    printf '%s\t%s\t%s\n' "$SLURM_JOB_ID" "${SLURM_RESTART_COUNT:-0}" "$(date +%H:%M:%S)" >>"$STARTS"
    log "requeue test, job $SLURM_JOB_ID, restart ${SLURM_RESTART_COUNT:-0}"
    ollama_start
    # the second pass asks again for every unreadable verdict, as the judge stage does
    run python -m arena --practice judge --dataset repliqa
    run python -m arena --practice judge --dataset repliqa
    log "requeue test: judging finished"
    ;;

  check)
    python - "$BACKUP" "$JUDGMENTS" "$STARTS" "$ARENA_DATA_DIR/run-state/requeue-test.passed" <<'PY'
import sys
from pathlib import Path
from arena import practice
from arena.io import read_jsonl, verdict_key

backup, judgments, starts, marker = map(Path, sys.argv[1:])
before = {verdict_key(r) for r in read_jsonl(backup)}
rows = list(read_jsonl(judgments))
after = [verdict_key(r) for r in rows]
runs = [line.split("\t") for line in starts.read_text().splitlines() if line.strip()]
failed = []

def report(ok, what):
    print(f"{'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        failed.append(what)

report(len(runs) >= 2, f"the job started {len(runs)} times (needs 2 or more: it reached its limit and requeued;"
                       " 1 means judging finished first, so rerun with a shorter TEST_TIME)")
report(len({r[0] for r in runs}) == 1, f"every start kept the job id {runs[0][0] if runs else '?'}")
report([int(r[1]) for r in runs] == list(range(len(runs))),
       f"SLURM_RESTART_COUNT went {', '.join(r[1] for r in runs)}")
# Since ticket 24 the tie-break judge is not asked where the other judges gave the same valid verdict,
# so its verdicts of before the test on such trials stay away; any other missing verdict is a fault.
votes = {}
for r in rows:
    votes.setdefault(verdict_key(r)[:-1], {})[verdict_key(r)[-1]] = r
def settled(k):
    others = [r for j, r in votes.get(k[:-1], {}).items() if j != k[-1]]
    return (k[-1] == practice.JUDGES[-1] and len(others) >= 2 and all(r["status"] == "ok" for r in others)
            and len({r["correct"] for r in others}) == 1)
missing = before - set(after)
skipped = {k for k in missing if settled(k)}
report(not missing - skipped, f"{len(before) - len(missing)} of {len(before)} verdicts of before the test are back, "
       f"{len(skipped)} more not asked because the other judges agree, {len(missing - skipped)} missing")
extra = len(after) - len(set(after))
print(f"     {extra} verdicts asked twice (the unit in flight at each stop, plus the retry pass)")
print("ok   this check job ran only after the work job ended as COMPLETED (afterok held through the requeues)")
if failed:
    print(f"requeue test FAILED: {len(failed)} check(s)")
    sys.exit(1)
marker.parent.mkdir(parents=True, exist_ok=True)
marker.write_text(f"job {runs[0][0]}, {len(runs)} starts\n")
print(f"requeue test passed; wrote {marker}")
PY
    ;;

  *) die "unknown MODE $MODE" ;;
esac
