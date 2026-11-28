"""A provisional label sample for a test of the whole run: the author's 150 trial-run labels (RepLiQA,
qwen3.5:9b), written to labels/ in the format `annotate --make` writes, so run.sh, retest, agreement and
the choice of ticket 19's judges run unchanged. The final run replaces labels/ with the real sample and
every rater's sheet.

    python hpc/use_trial_labels.py TRIAL_DIR      (TRIAL_DIR holds the trial run's annotation.csv and
                                                   annotation_key.csv, data/trial-run/repliqa on the PC)

The trial run used another qwen3.5:9b digest (6488c96fa5fa; now 56671c2ab938), so an answer of this run
can differ from the one labelled. The script counts how many differ; the judges then judge text the
author did not see, which makes the provisional agreement noisier. Refuses to overwrite labels/.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402

from arena import config  # noqa: E402
from arena.io import read_jsonl, trial_key  # noqa: E402

DATASET = "repliqa"


def main(trial_dir: Path) -> int:
    generations = config.dataset_dir(DATASET) / "generations.jsonl"
    print(f"data directory: {config.DATA_DIR}")
    if not generations.exists():
        print(f"no {generations}: export ARENA_DATA_DIR (hpc/env.sh) before running this by hand")
        return 1
    labels = config.labels_dir()
    if (labels / "annotation_key.csv").exists():
        print(f"{labels / 'annotation_key.csv'} exists: move labels/ aside first")
        return 1
    sheet = pd.read_csv(trial_dir / "annotation.csv")
    key = pd.read_csv(trial_dir / "annotation_key.csv")
    if list(sheet.item) != list(key.item) or sheet.human_correct.isna().any():
        print("the sheet and the key do not list the same items, or the sheet has unlabelled rows")
        return 1
    key = key.assign(dataset=DATASET, generator=config.LEGACY_GENERATOR)[
        ["item", "set", "dataset", "query_id", "condition", "generator"]]

    gens = {trial_key(g): g["answer"] for g in read_jsonl(generations)}
    trials = list(zip(key.query_id, key.condition, key.generator))
    missing = [t for t in trials if t not in gens]
    same = sum(gens[t].strip() == a.strip() for t, a in zip(trials, sheet.answer) if t in gens)
    print(f"{len(trials)} labelled trials; this run has {len(trials) - len(missing)} of them, "
          f"{same} with the very answer that was labelled, {len(trials) - len(missing) - same} with another")
    if missing:
        print("missing in generations.jsonl, so the judges cannot judge them:", missing[:5], "...")
        return 1

    labels.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(labels / "annotation.csv", index=False)
    key.to_csv(labels / "annotation_key.csv", index=False)
    (labels / "PROVISIONAL").write_text(
        f"labels/ holds the author's trial-run labels (hpc/use_trial_labels.py): {same} of {len(trials)} answers "
        "as labelled. A test of the run only; the final run replaces labels/ with annotate --make and every rater.\n")
    print(f"wrote {labels / 'annotation.csv'}, {labels / 'annotation_key.csv'} and {labels / 'PROVISIONAL'}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
