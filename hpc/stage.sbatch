#!/bin/bash
#SBATCH --job-name=arena-stage
# One stage of the run, one job. submit.sh passes every resource flag on the sbatch command line, from
# env.sh, HPC_DIR (the hpc/ directory of the clone) through --export, and these VAR=VALUE arguments:
#   QUERY_SET   exploration | confirmation | all (default all)
#   JUDGES      comma-separated judges for the judge stage (default: every judge of config.py)
#   KEYS        comma-separated retrieval keys for the retrieve stage, bm25 included
#   TICKET      the ticket the verify stage checks
# Usage: sbatch [flags] stage.sbatch <stage> [VAR=VALUE ...]
# Array stages map SLURM_ARRAY_TASK_ID to a dataset (0 repliqa, 1 mirage); retrieve maps it to
# (dataset, retrieval key). Each stage resumes when resubmitted, and ends with a check of its outputs.
set -euo pipefail

: "${HPC_DIR:?submit through hpc/submit.sh}"
# shellcheck source=hpc/lib.sh
source "$HPC_DIR/lib.sh"
load_env
activate
trap on_time_limit USR1

STAGE="$1"
for kv in "${@:2}"; do
  [[ "$kv" =~ ^(QUERY_SET|JUDGES|KEYS|TICKET)=.*$ ]] || die "unexpected argument $kv"
  export "${kv?}"
done
TASK="${SLURM_ARRAY_TASK_ID:-0}"
QUERY_SET="${QUERY_SET:-all}"
SET_FLAG=()
[[ "$QUERY_SET" != all ]] && SET_FLAG=(--set "$QUERY_SET")
DATASET="${DATASETS[$TASK % 2]}"
check() { run python "$HPC_DIR/check_outputs.py" "$@"; }

log "stage $STAGE, job ${SLURM_JOB_ID:-none}, task $TASK, node $(hostname), restart ${SLURM_RESTART_COUNT:-0}"
log "git $(git -C "$REPO_DIR" describe --tags --always --dirty), data $ARENA_DATA_DIR, offline ${HF_HUB_OFFLINE:-0}"

case "$STAGE" in
  offline-check)
    # board step 6 without the network: every embedding model loads at its pin from the HF cache;
    # KEYS limits it to some models (block 2)
    run python -m arena check --embeddings --no-ollama ${KEYS:+--models "$KEYS"}
    ;;

  corpus)
    run python -m arena corpus --dataset "$DATASET"   # builds the corpus, the 1,400 queries and the gold (ticket 05)
    check corpus --dataset "$DATASET"
    ;;

  check-models)
    # repliqa closes ticket 08; mirage records its own manifest digests (practice-run report, step 2)
    ollama_start
    rc=0
    for d in "${DATASETS[@]}"; do
      run python -m arena check-models --dataset "$d" || rc=$?  # 1 unless all six models pass
      cp "$ARENA_DATA_DIR/$d/model_check.json" "$LOG_DIR/model_check-$d-${SLURM_JOB_ID:-local}.json"
    done
    for m in $(config_list GENERATORS) $(config_list JUDGES); do ollama_stop_model "$m"; done
    exit "$rc"
    ;;

  retrieve)
    IFS=, read -r -a keys <<<"${KEYS:?}"
    DATASET="${DATASETS[TASK / ${#keys[@]}]}"
    key="${keys[TASK % ${#keys[@]}]}"
    log "retrieve $key on $DATASET"
    if [[ "$key" == bm25 ]]; then
      run python -m arena retrieve --dataset "$DATASET" --bm25-only
    else
      run python -m arena retrieve --dataset "$DATASET" --models "$key" --skip-bm25
    fi
    check retrieve --dataset "$DATASET" --keys "$key"
    ;;

  generate)
    ollama_start
    for g in $(config_list GENERATORS); do
      run python -m arena generate --dataset "$DATASET" "${SET_FLAG[@]}" --generator "$g"
      ollama_stop_model "$g"
    done
    run python -m arena manifest --dataset "$DATASET"   # every digest and revision, while Ollama serves
    check generate --dataset "$DATASET" --set "$QUERY_SET"
    ;;

  judge)
    ollama_start
    IFS=, read -r -a judges <<<"${JUDGES:-$(config_list JUDGES | paste -sd,)}"
    for j in "${judges[@]}"; do
      # the second pass asks again for every verdict the first could not parse (spec amendments §1.1)
      run python -m arena judge --dataset "$DATASET" "${SET_FLAG[@]}" --judge "$j"
      run python -m arena judge --dataset "$DATASET" "${SET_FLAG[@]}" --judge "$j"
      ollama_stop_model "$j"
    done
    check judge --dataset "$DATASET" --set "$QUERY_SET" --judges "$(IFS=,; echo "${judges[*]}")"
    ;;

  retest)
    ollama_start
    run python -m arena retest --dataset "$DATASET"
    ollama_stop_model "$(config_list JUDGES | sed -n 1p)"
    ;;

  similarity)
    run python -m arena similarity --dataset "$DATASET" "${SET_FLAG[@]}"
    check similarity --dataset "$DATASET" --set "$QUERY_SET"
    ;;

  score)
    run python -m arena score --dataset "$DATASET"   # keeps the recorded digests without Ollama (fix B2)
    check score --dataset "$DATASET"
    ;;

  geometry)
    run python -m arena geometry --dataset "$DATASET"
    check geometry --dataset "$DATASET"
    ;;

  stopping-rule)
    run python -m arena stopping-rule
    ;;

  notebook)
    run python "$HPC_DIR/run_notebook.py"   # once per dataset and generator
    ;;

  verify)
    check ticket --ticket "${TICKET:?}"
    ;;

  *) die "unknown stage $STAGE" ;;
esac
log "stage $STAGE done"
