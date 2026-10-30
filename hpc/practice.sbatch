#!/bin/bash
#SBATCH --job-name=arena-practice
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=arena-practice-%j.out
# A quick end-to-end test of the cluster: every stage of tickets 17-20 in one GPU job, in practice mode
# (arena/practice.py): small stand-in models, 12 exploration and 40 confirmation queries per dataset,
# outputs only in data/practice/ of the clone. The real run's ARENA_DATA_DIR is never touched.
#
#   sbatch -A <account> -p <gpu-partition> hpc/practice.sbatch     (from the clone's root)
#   DRY_RUN=1 bash hpc/practice.sbatch                             (prints the steps, runs nothing)
#
# Steps run in order; a failed step stops the job, except the ones in EXPECTED_FAIL. Resubmitting
# resumes: every arena command skips finished work, and the label sheets are made only once. Each step's exit code and wall time go to
# hpc/logs/practice-<jobid>.tsv.
set -uo pipefail

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$HPC_DIR/lib.sh" ]] || HPC_DIR="${SLURM_SUBMIT_DIR:-$PWD}/hpc"   # sbatch runs a spooled copy
# shellcheck source=hpc/lib.sh
source "$HPC_DIR/lib.sh"
load_env
DRY_RUN="${DRY_RUN:-0}"

# retest reads <dataset>/annotation_key.csv, annotate --make writes labels/ (practice report, bug B5)
EXPECTED_FAIL=" retest-repliqa "
PRACTICE_DIR="$REPO_DIR/data/practice"
TSV="$LOG_DIR/practice-${SLURM_JOB_ID:-dry}.tsv"
FAILED_EXPECTED=()

step() {  # step LABEL CMD...
  local label="$1"; shift
  if ((DRY_RUN)); then printf '%-26s %s\n' "$label" "$*"; return 0; fi
  log "===== $label: $*"
  local t0=$SECONDS rc=0
  "$@" || rc=$?
  printf '%s\t%s\t%s\n' "$label" "$rc" "$((SECONDS - t0))" >>"$TSV"
  if ((rc == 0)); then return 0; fi
  if [[ "$EXPECTED_FAIL" == *" $label "* ]]; then
    log "$label failed (exit $rc), as expected; going on"
    FAILED_EXPECTED+=("$label")
    return 0
  fi
  die "$label failed (exit $rc); fix it, then resubmit: finished steps are skipped"
}
# once FILE LABEL CMD...: a step that refuses to overwrite its output (the label sheets) runs only while FILE is missing
once() {
  local file="$1"; shift
  if ((!DRY_RUN)) && [[ -f "$file" ]]; then log "skip $1: ${file#"$REPO_DIR"/} exists from an earlier job"; return 0; fi
  step "$@"
}
A() { python -m arena --practice "$@"; }   # a real arena command on the stand-ins
P() { python -m arena.practice "$@"; }     # a practice-only step

if ((DRY_RUN)); then
  log "dry run: the steps of the job"
else
  activate
  mkdir -p "$LOG_DIR"
  # a data/practice/ that this test did not create (e.g. copied from the PC) would make every step skip
  if [[ -d "$PRACTICE_DIR" && ! -f "$PRACTICE_DIR/HPC_TEST" ]]; then
    die "$PRACTICE_DIR exists and is not from this test: move it aside first (mv data/practice data/practice-pc)"
  fi
  mkdir -p "$PRACTICE_DIR"
  [[ -f "$PRACTICE_DIR/HPC_TEST" ]] || echo "created by hpc/practice.sbatch, job ${SLURM_JOB_ID:-}" >"$PRACTICE_DIR/HPC_TEST"
  # ticket 17 already encoded both corpora with the stand-in models; a cache file's name hashes the model
  # fingerprint and the corpus, so retrieve uses a copied file only if it matches, and encodes otherwise
  for d in "${DATASETS[@]}"; do
    mkdir -p "$PRACTICE_DIR/cache/$d"
    for k in $(python -c "from arena import practice as p; print(*p.BLOCK_0, *p.SENSITIVITY, *p.BLOCK_1, p.BLOCK_2.key)"); do
      cp -n "$ARENA_CACHE_DIR/$d/$k"-*.npy "$ARENA_CACHE_DIR/$d/$k"-*.timing.json "$PRACTICE_DIR/cache/$d/" 2>/dev/null || true
    done
  done
  log "seeded the embedding cache: $(find "$PRACTICE_DIR/cache" -name '*.npy' | wc -l) vector files"
  printf 'step\texit\twall_s\n' >"$TSV"
  log "practice test in $PRACTICE_DIR; steps in $TSV"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  ollama_start
  for m in $(python -c "from arena import practice; print(*practice.GENERATORS, *practice.JUDGES)"); do
    step "pull-$m" "$OLLAMA_BIN" pull "$m"
  done
fi

step check A check
for d in "${DATASETS[@]}"; do
  step "corpus-$d" A corpus --dataset "$d"
  step "trim-$d" P trim --dataset "$d"
  step "check-models-$d" A check-models --dataset "$d"
  step "retrieve-$d" A retrieve --dataset "$d"
  step "gen-expl-$d" A generate --dataset "$d" --set exploration
done

# ticket 18: the label sample, two more rater sheets, scripted labels in place of the raters
once "$PRACTICE_DIR/labels/annotation.csv" annotate-make A annotate --make
once "$PRACTICE_DIR/labels/annotation_rater_b.csv" make-rater-b A annotate --make-rater rater_b
once "$PRACTICE_DIR/labels/annotation_rater_c.csv" make-rater-c A annotate --make-rater rater_c
step label P label
for d in "${DATASETS[@]}"; do
  step "judge-expl-$d" A judge --dataset "$d" --set exploration
done
step spoil-repliqa P spoil --dataset repliqa --trials 6        # unreadable verdicts, so the retry runs
step judge-retry-repliqa A judge --dataset repliqa --set exploration
step retest-repliqa A retest --dataset repliqa
step agreement A agreement

# ticket 19: confirmation set; judge and score pass the prereg guard only on the frozen analysis code
for d in "${DATASETS[@]}"; do
  step "gen-conf-$d" A generate --dataset "$d" --set confirmation
  step "judge-conf-$d" A judge --dataset "$d" --set confirmation
  step "similarity-$d" A similarity --dataset "$d"
  step "score-$d" A score --dataset "$d"
done

# ticket 20: stopping rule, a stand-in block 2 through every stage, geometry, the notebook
step stopping-rule A stopping-rule
step draw-block-2 P draw-block-2
for d in "${DATASETS[@]}"; do
  step "b2-retrieve-$d" A retrieve --dataset "$d" --models bge-small --skip-bm25
  step "b2-generate-$d" A generate --dataset "$d"
  step "b2-judge-$d" A judge --dataset "$d"
  step "b2-similarity-$d" A similarity --dataset "$d"
  step "b2-score-$d" A score --dataset "$d"
  step "geometry-$d" A geometry --dataset "$d"
done
for d in "${DATASETS[@]}"; do
  for g in $( ((DRY_RUN)) && echo "<generator>" || python -c "from arena import practice; print(*practice.GENERATORS)"); do
    step "notebook-$d-$g" P notebook --dataset "$d" --generator "$g"
  done
done

((DRY_RUN)) && exit 0
log "practice test done; steps that failed as expected: ${FAILED_EXPECTED[*]:-none}"
column -t -s $'\t' "$TSV"
