"""Practice mode: the whole remaining pipeline (tickets 17-20) on this PC at toy scale, to find broken
steps before HPC time is spent. Opt in with `python -m arena --practice <command>`; the practice-only
steps run as `python -m arena.practice <step>`.

`activate` swaps small Ollama models in for config.GENERATORS and config.JUDGES, a few small embedding
models in for the roster, and data/practice/ in for the data directory, at runtime only: config.py is
frozen under the tag prereg-analysis and stays as it is. data/practice/PRACTICE marks the directory,
and a command without `--practice` refuses it.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

from . import config

PRACTICE_DIR = config.ROOT / "data" / "practice"
MARKER = "PRACTICE"
# one family each, none shared with another stand-in, so check_families passes as in the real run
GENERATORS = ("qwen3:0.6b", "granite4:350m", "smollm2:360m")
JUDGES = ("gemma3:1b", "llama3.2:1b", "falcon3:1b")  # first: the tie-break judge
BLOCK_0 = ("minilm-l6", "minilm-l12")                # the all-MiniLM ladder
SENSITIVITY = ("minilm-l12-512",)
BLOCK_1 = ("static-retrieval-mrl-en-v1",)
LADDERS = ("all-MiniLM", "bge-en-v1.5")  # two, as plt.subplots(2, n) in the notebook needs n > 1
# 12 exploration queries fill the label sample's No-Context cells; with fewer than ~40 confirmation queries a
# bootstrap resample often holds only queries with one Hit@5 pattern and stats.bridge meets a singular matrix
N_EXPLORATION, N_CONFIRMATION = 12, 40

_REAL = {s.key: s for s in config.roster()}
_REAL_SENSITIVITY = dict(config.SENSITIVITY)
# a block-0 model stands in for the draw of block 2, so practice runs never load config.BLOCK_2
BLOCK_2 = dataclasses.replace(_REAL["bge-small"], block=2)
PATCHED = ("DATA_DIR", "CACHE_DIR", "GENERATORS", "JUDGES", "ROSTER", "SENSITIVITY", "BLOCK_1", "BLOCK_2",
           "FALLBACKS", "LADDERS", "_BLOCKS")


def block_2_drawn() -> bool:
    return (PRACTICE_DIR / "block_2.json").exists()


def activate() -> None:
    config.DATA_DIR, config.CACHE_DIR = PRACTICE_DIR, PRACTICE_DIR / "cache"
    config.GENERATORS, config.JUDGES = GENERATORS, JUDGES
    config.ROSTER = [_REAL[k] for k in BLOCK_0]
    config.SENSITIVITY = {base: s for base, s in _REAL_SENSITIVITY.items() if s.key in SENSITIVITY}
    config.BLOCK_1 = [_REAL[k] for k in BLOCK_1]
    config.BLOCK_2 = [BLOCK_2] if block_2_drawn() else []
    config.FALLBACKS = {}
    config.LADDERS = LADDERS
    config._BLOCKS = {s.key: s.block for s in config.roster()}
    PRACTICE_DIR.mkdir(parents=True, exist_ok=True)
    (PRACTICE_DIR / MARKER).write_text("stand-in models of arena/practice.py; never part of a real run\n")


class PracticeData(RuntimeError):
    pass


def refuse_unless_active(practice: bool) -> None:
    if not practice and (config.DATA_DIR / MARKER).exists():
        raise PracticeData(f"{config.DATA_DIR} holds a practice run; pass --practice or point ARENA_DATA_DIR elsewhere")


def trim(dataset: str) -> dict:
    """Keeps the first N_EXPLORATION exploration and N_CONFIRMATION confirmation queries by qid."""
    from .io import read_jsonl, write_jsonl
    path = config.dataset_dir(dataset) / "queries.jsonl"
    queries = sorted(read_jsonl(path), key=lambda q: q["qid"])
    keep = ([q for q in queries if q["exploration"]][:N_EXPLORATION]
            + [q for q in queries if not q["exploration"]][:N_CONFIRMATION])
    write_jsonl(path, sorted(keep, key=lambda q: q["qid"]))
    return {"dataset": dataset, "before": len(queries), "after": len(keep)}


def draw_block_2() -> Path:
    """Stands in for docs/research/roster-block/draw.py drawing block 2 and config.py listing it."""
    path = PRACTICE_DIR / "block_2.json"
    PRACTICE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"drawn": [BLOCK_2.key], "stand_in_for": "docs/research/roster-block/draw.py"}))
    return path


def spoil(dataset: str, n_trials: int, judges: int = 1) -> int:
    """Turns the latest verdict of `judges` panel judges on the first n_trials exploration trials into
    an unreadable one, in place, as if that ask had failed: the schema keeps the stand-ins' replies
    parseable, so the retry of the judge stage would otherwise never run."""
    from .io import read_jsonl, trial_key, verdict_key, write_jsonl
    path = config.dataset_dir(dataset) / "judgments.jsonl"
    rows = list(read_jsonl(path))
    trials = sorted({trial_key(r) for r in rows})[:n_trials]
    targets = {(*t, j) for t in trials for j in config.JUDGES[1:1 + judges]}
    last = {verdict_key(r): i for i, r in enumerate(rows)}
    for key in targets:
        rows[last[key]] |= {"correct": None, "status": "parse_error", "raw": "spoiled by arena.practice"}
    write_jsonl(path, rows)
    return len(targets)


ERROR_RATE = {"author": 0.05, "rater_b": 0.10, "rater_c": 0.15}


def scripted_label(item: int, rater: str, question: str, reference: str, answer: str) -> int:
    """A rater who calls an answer correct when it holds half the reference's content words, and
    flips a fixed, rater-specific share of calls."""
    from .datasets import answer_recall
    call = int(answer_recall(reference.split(" | "), str(answer)) >= 0.5)
    roll = int(hashlib.sha256(f"{rater}|{item}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return 1 - call if roll < ERROR_RATE[rater] else call


def label() -> list[Path]:
    """Fills human_correct in annotation.csv and in each annotation_<rater>.csv `annotate --make-rater` wrote."""
    import pandas as pd
    d = config.labels_dir()
    out = []
    for rater in ERROR_RATE:
        path = d / ("annotation.csv" if rater == "author" else f"annotation_{rater}.csv")
        sheet = pd.read_csv(path)
        sheet["human_correct"] = [scripted_label(r.item, rater, r.question, r.reference, r.answer)
                                  for r in sheet.itertuples()]
        sheet.to_csv(path, index=False)
        out.append(path)
    return out


def notebook(dataset: str = "repliqa", generator: str = GENERATORS[0], timeout_s: int = 3600) -> Path:
    """Runs notebooks/analysis_v2.ipynb end to end on the practice data, unchanged but for one first
    cell that activates practice mode and the values of DATASET and GENERATOR; writes the executed
    copy into data/practice/."""
    import re

    import nbformat
    from nbclient import NotebookClient
    src = config.ROOT / "notebooks" / "analysis_v2.ipynb"
    nb = nbformat.read(src, as_version=4)
    for cell in nb.cells:
        cell.source = re.sub(r"^DATASET = .*$", f"DATASET = {dataset!r}", cell.source, flags=re.M)
        cell.source = re.sub(r"^GENERATOR = .*$", f"GENERATOR = {generator!r}", cell.source, flags=re.M)
    nb.cells.insert(0, nbformat.v4.new_code_cell(
        f"import sys; sys.path.insert(0, {str(config.ROOT)!r})\nfrom arena import practice; practice.activate()"))
    NotebookClient(nb, timeout=timeout_s, kernel_name="python3",
                   resources={"metadata": {"path": str(src.parent)}}).execute()
    out = PRACTICE_DIR / f"analysis_v2.{dataset}.{generator.replace(':', '_')}.ipynb"
    nbformat.write(nb, out)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m arena.practice", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    sub.add_parser("trim", help="keep a few queries per set").add_argument(
        "--dataset", required=True, choices=list(config.DATASETS))
    s = sub.add_parser("spoil", help="make the latest verdict of a few trials unreadable, to exercise the retry")
    s.add_argument("--dataset", required=True, choices=list(config.DATASETS))
    s.add_argument("--trials", type=int, default=6)
    s.add_argument("--judges", type=int, default=1, choices=[1, 2])
    sub.add_parser("label", help="scripted labels of three raters on the label sample")
    sub.add_parser("draw-block-2", help="stand-in for the block-2 draw")
    s = sub.add_parser("notebook", help="run notebooks/analysis_v2.ipynb on the practice data")
    s.add_argument("--dataset", default="repliqa", choices=list(config.DATASETS))
    s.add_argument("--generator", default=GENERATORS[0], choices=GENERATORS)
    a = p.parse_args(argv)
    activate()
    if a.step == "trim":
        print(trim(a.dataset))
    elif a.step == "spoil":
        print(spoil(a.dataset, a.trials, a.judges), "verdicts spoiled")
    elif a.step == "label":
        print(*label(), sep="\n")
    elif a.step == "draw-block-2":
        print(draw_block_2())
    else:
        print(notebook(a.dataset, a.generator))
    return 0


if __name__ == "__main__":
    sys.exit(main())
