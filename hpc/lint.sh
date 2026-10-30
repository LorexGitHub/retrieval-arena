#!/bin/bash
# Lint every script in hpc/: shellcheck when installed (pip install shellcheck-py brings it anywhere),
# else bash -n; py_compile for the Python files. Exit 1 on any finding.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
shells=(hpc/*.sh hpc/*.sbatch)
rc=0
if command -v shellcheck >/dev/null 2>&1; then
  shellcheck --version | sed -n 2p
  shellcheck -x -s bash -P SCRIPTDIR -P . "${shells[@]}" || rc=1
else
  echo "shellcheck not found: syntax check only (bash -n)"
  for f in "${shells[@]}"; do bash -n "$f" || rc=1; done
fi
for f in hpc/*.py; do python -m py_compile "$f" || rc=1; done
((rc == 0)) && echo "lint: clean"
exit "$rc"
