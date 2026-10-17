"""Small JSONL helpers. Every stage appends one JSON object per finished unit, so a crash
loses at most the unit in flight and a rerun resumes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator

from . import config


def read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # a line cut off by a crash: ignore, the unit will be redone
                continue


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


class Appender:
    """Append-and-flush writer for resumable stages."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = path.open("a", encoding="utf-8")

    def write(self, row: dict) -> None:
        self._f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def sha(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def generator_of(row: dict) -> str:
    """A row without a generator predates spec amendments §0 and came from LEGACY_GENERATOR."""
    return row.get("generator") or config.LEGACY_GENERATOR


def trial_key(row: dict) -> tuple[str, str, str]:
    """(qid, condition, generator) of a generation, similarity, secondary or verdict row (spec amendments §0)."""
    return row["qid"], row["condition"], generator_of(row)


def verdict_key(row: dict) -> tuple[str, str, str, str]:
    """(qid, condition, generator, judge) of a verdict row."""
    return *trial_key(row), row["judge"]
