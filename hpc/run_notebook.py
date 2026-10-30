"""Ticket 20 step 4: run notebooks/analysis_v2.ipynb end to end once per dataset and generator, on the
frozen code. The notebook is unchanged but for the values of DATASET and GENERATOR, set the way
arena/practice.py sets them. Writes $ARENA_DATA_DIR/notebooks/analysis_v2.<dataset>.<generator>.ipynb."""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nbformat  # noqa: E402
from nbclient import NotebookClient  # noqa: E402

from arena import config  # noqa: E402

SRC = config.ROOT / "notebooks" / "analysis_v2.ipynb"


def out_path(dataset: str, generator: str) -> Path:
    return config.DATA_DIR / "notebooks" / f"analysis_v2.{dataset}.{generator.replace(':', '_')}.ipynb"


def run(dataset: str, generator: str) -> Path:
    nb = nbformat.read(SRC, as_version=4)
    for cell in nb.cells:
        cell.source = re.sub(r"^DATASET = .*$", f"DATASET = {dataset!r}", cell.source, flags=re.M)
        cell.source = re.sub(r"^GENERATOR = .*$", f"GENERATOR = {generator!r}", cell.source, flags=re.M)
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(SRC.parent)}}).execute()
    out = out_path(dataset, generator)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out)
    return out


if __name__ == "__main__":
    for d in config.DATASETS:
        for g in config.GENERATORS:
            print("wrote", run(d, g), flush=True)
