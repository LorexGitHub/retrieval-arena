import hashlib
import re

import numpy as np
import pytest

from arena import config, prereg
from arena.datasets import Dataset


class HashEncoder:
    """Bag-of-words hashing encoder: deterministic, no downloads, retrieves by word overlap.
    `noise` degrades it so several fake embedding models differ in quality. It does not truncate;
    `max_seq_length` only feeds the cache key."""

    def __init__(self, dim: int = 256, noise: float = 0.0, seed: int = 0, max_seq_length: int = 512):
        self.dim, self.noise, self.rng = dim, noise, np.random.default_rng(seed)
        self.max_seq_length = max_seq_length

    def _vec(self, text):
        v = np.zeros(self.dim, np.float32)
        for w in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return v

    def encode(self, texts, *, is_query):
        m = np.stack([self._vec(t) for t in texts])
        if self.noise:
            m = m + self.noise * self.rng.standard_normal(m.shape).astype(np.float32)
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(n == 0, 1, n)


COLORS = ["red", "blue", "green", "amber", "violet", "silver", "golden", "crimson", "teal", "ivory"]
ANIMALS = ["fox", "otter", "heron", "lynx", "badger", "falcon", "marten", "ibex", "crane", "viper"]


def make_dataset(n=40) -> Dataset:
    chunks, queries = [], []
    for i in range(n):
        name = f"Zorblat{i}"
        color, animal = COLORS[i % 10], ANIMALS[(i * 3) % 10]
        chunks.append({"id": f"d{i}#0", "text": f"{name} is a town known for its {color} {animal} statue and river."})
        chunks.append({"id": f"d{i}#1", "text": f"The mayor of {name} collects stamps and plays chess on Sundays."})
        queries.append({"qid": f"q{i:03d}", "query": f"What statue is {name} known for?",
                        "answers": [f"{color} {animal} statue"],
                        "gold": [f"d{i}#0"], "gold_annotated": [f"d{i}#0"], "gold_t06": [f"d{i}#0"],
                        "document_id": f"d{i}"})
    return Dataset("repliqa", chunks, queries)


@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "data" / "cache")
    monkeypatch.setattr(config, "GENERATORS", ("fake-gen",))  # the fakes of test_pipeline
    monkeypatch.setattr(config, "JUDGES", ("fake-judge",))
    monkeypatch.setattr(prereg, "require_frozen", lambda root=None: None)  # tests/test_prereg.py tests the guard
    return tmp_path
