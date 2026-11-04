#!/bin/bash
# Login node, once, after env.sh is filled in: the Python venv from requirements-v2.txt and Ollama as a
# user binary. Needs internet on the login node. Safe to rerun: an existing venv is updated in place
# and an installed Ollama of the pinned version is kept.
set -euo pipefail

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=hpc/lib.sh
source "$HPC_DIR/lib.sh"
load_env
require_filled HPC_MODULES REPO_DIR SCRATCH_DIR ARENA_DATA_DIR
mkdir -p "$SCRATCH_DIR" "$ARENA_DATA_DIR" "$ARENA_CACHE_DIR" "$HF_HOME" "$OLLAMA_DIR" "$OLLAMA_MODELS" "$LOG_DIR"

load_modules
export PIP_CACHE_DIR="$SCRATCH_DIR/pip-cache"   # not the 25 GB home
[[ -d "$VENV_DIR" ]] || "$PYTHON" -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" --version || die "the venv's Python does not run (was its interpreter removed?): move $VENV_DIR aside and rerun"
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"
python --version
python -m pip install --upgrade pip
python -m pip install -r "$REPO_DIR/requirements-v2.txt" huggingface_hub nbconvert
(cd "$REPO_DIR" && python -m pytest -q) || die "the test suite fails on the cluster's Python"

if [[ -x "$OLLAMA_DIR/bin/ollama" ]] && "$OLLAMA_DIR/bin/ollama" --version 2>&1 | grep -q "$OLLAMA_VERSION"; then
  log "Ollama $OLLAMA_VERSION already in $OLLAMA_DIR"
else
  base="https://github.com/ollama/ollama/releases/download/v$OLLAMA_VERSION"
  tmp="$(mktemp -d)"
  if curl -fL -o "$tmp/o.tar.zst" "$base/ollama-linux-amd64.tar.zst"; then
    if command -v unzstd >/dev/null 2>&1; then
      tar --use-compress-program=unzstd -xf "$tmp/o.tar.zst" -C "$OLLAMA_DIR"
    else  # no zstd on the cluster: Python's zstandard package in the venv
      python -m pip install -q zstandard
      python -c 'import sys, tarfile, zstandard
with open(sys.argv[1], "rb") as f:
    tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(f), mode="r|").extractall(sys.argv[2])' \
        "$tmp/o.tar.zst" "$OLLAMA_DIR"
    fi
  elif curl -fL -o "$tmp/o.tgz" "$base/ollama-linux-amd64.tgz"; then
    tar -xzf "$tmp/o.tgz" -C "$OLLAMA_DIR"
  else
    die "no Linux asset for Ollama $OLLAMA_VERSION at $base"
  fi
  rm -rf "$tmp"
fi
"$OLLAMA_DIR/bin/ollama" --version
log "installed; next: hpc/prefetch.sh"
