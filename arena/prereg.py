"""The frozen analysis plan: no confirmation query gets a verdict or a score before the tag
(spec amendments §9 step 5; review board pre-run step 9)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from . import config

TAG = "prereg-analysis"
# prompts.py stays open for the one revision of the judge prompt (spec amendments §1.3); llm, generate,
# retrieve and cli for transport and pipeline fixes on the HPC.
ANALYSIS_CODE = ("arena/config.py", "arena/datasets.py", "arena/metrics.py", "arena/score.py", "arena/stats.py",
                 "arena/geometry.py", "arena/judge.py", "arena/annotate.py")


class NotFrozen(RuntimeError):
    pass


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    except FileNotFoundError:
        raise _refuse(f"git is not available to check the tag {TAG}") from None


def _refuse(why: str) -> NotFrozen:
    return NotFrozen("the confirmation queries are scored only under the frozen analysis plan "
                     f"(docs/analysis-plan.md, spec amendments §9 step 5): {why}")


def require_frozen(root: Path = config.ROOT) -> None:
    """Pass only if the tag exists, is an ancestor of HEAD, and the working tree's ANALYSIS_CODE equals it."""
    if _git(root, "rev-parse", "--git-dir").returncode != 0:
        raise _refuse(f"{root} is not a git checkout")
    if _git(root, "rev-parse", "--verify", "--quiet", f"refs/tags/{TAG}").returncode != 0:
        raise _refuse(f"the tag {TAG} does not exist; commit the analysis code and `git tag {TAG}`")
    if _git(root, "merge-base", "--is-ancestor", TAG, "HEAD").returncode != 0:
        raise _refuse(f"the tag {TAG} is not an ancestor of HEAD; check out a commit that descends from it")
    diff = _git(root, "diff", "--name-only", TAG, "--", *ANALYSIS_CODE)
    if diff.returncode != 0:
        raise _refuse(f"git diff against {TAG} failed: {diff.stderr.strip()}")
    if changed := diff.stdout.split():
        raise _refuse(f"the analysis code differs from the tag {TAG}: {', '.join(changed)}; "
                      "restore it, or amend the pre-registration before moving the tag")
