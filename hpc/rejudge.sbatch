#!/bin/bash
#SBATCH --job-name=arena-rejudge
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=arena-rejudge-%j.out
# Re-judge labelled sheets with the test run's and the current judge prompt (hpc/rejudge.py). Submit from
# the clone's root with the GPU partition of env.sh; the sheets lie in $ARENA_DATA_DIR/rejudge/:
#   source hpc/env.sh; sbatch -p "$GPU_PARTITION" -A "$SLURM_ACCOUNT" --gres="$GPU_GRES_JUDGE" hpc/rejudge.sbatch
set -euo pipefail

HPC_DIR="${SLURM_SUBMIT_DIR:-$PWD}/hpc"
# shellcheck source=hpc/lib.sh
source "$HPC_DIR/lib.sh"
load_env
activate
ollama_start

IN="$ARENA_DATA_DIR/rejudge"
python "$HPC_DIR/rejudge.py" run "$IN/rejudge.jsonl" "$IN"/*.csv
python "$HPC_DIR/rejudge.py" summary "$IN/rejudge.jsonl" "$IN"/*.csv | tee "$IN/summary.txt"
