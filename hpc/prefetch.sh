#!/bin/bash
# After install.sh, on the login node or as a CPU job (where the compute nodes reach the internet):
# everything the jobs read from the network, fetched ahead so jobs can run offline. Safe to rerun;
# finished downloads are skipped.
#   1. the six Ollama models into OLLAMA_MODELS, each digest compared with any manifest.json of the run
#   2. every Hugging Face model and dataset at the revision config.py pins, into HF_HOME, then a check
#      that each loads with the network switched off
# Login nodes often limit long processes; if this one is killed, rerun it (or run it in tmux/screen).
set -euo pipefail

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=hpc/lib.sh
source "$HPC_DIR/lib.sh"
load_env
# prefetching is the one job that must reach the network; prefetch_hf.py tests offline loading itself
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
activate
mkdir -p "$LOG_DIR"

ollama_start   # on the login node: a pull goes through a server, and no model is loaded
for m in $(config_list GENERATORS) $(config_list JUDGES); do
  log "pull $m"
  "$OLLAMA_BIN" pull "$m"
done
python "$HPC_DIR/prefetch_hf.py" --ollama-digests
ollama_shutdown
