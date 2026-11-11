"""Spec amendments §6.1: linear CKA, top-k overlap and verdict agreement between embedding models."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from arena import cli, config, datasets, generate, judge, retrieve, score
from arena.config import EmbeddingSpec
from arena.geometry import cluster_order, duplicates, linear_cka, topk_jaccard, verdict_agreement
from arena.llm import FakeLLM

from .conftest import HashEncoder, make_dataset
from .test_pipeline import FAKE_SPEC, fake_generator, fake_judge

QUIET = {"log": lambda *a: None}


def test_cka_of_a_matrix_with_itself_is_one():
    X = np.random.default_rng(0).standard_normal((300, 20))
    assert linear_cka(X, X) == pytest.approx(1.0)
    assert linear_cka(X + 5.0, X) == pytest.approx(1.0), "columns are centred"


def test_cka_is_unchanged_under_rotation_and_scaling():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((500, 16))
    Z = np.hstack([X[:, :6], rng.standard_normal((500, 10))])
    Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    base = linear_cka(X, Z)
    assert 0.2 < base < 0.8, "Z shares part of X's signal"
    assert linear_cka(X @ Q * 3.5, Z) == pytest.approx(base)
    assert linear_cka(X, X @ Q * 0.2) == pytest.approx(1.0)


def test_cka_compares_widths_and_is_near_zero_for_independent_matrices():
    rng = np.random.default_rng(2)
    X, Y = rng.standard_normal((5000, 32)), rng.standard_normal((5000, 16))
    assert linear_cka(X, Y) < 0.02
    assert linear_cka(X, X[:, :16]) > 0.4, "a subset of X's columns shares its signal"


def test_jaccard_counts_only_the_top_k_and_the_queries_both_rank():
    a = {"q1": ["x", "y", "z"], "q2": ["x", "y", "w"], "q3": ["p", "q", "r"]}
    b = {"q1": ["y", "x", "a"], "q2": ["x", "v", "w"]}
    assert topk_jaccard(a, b, k=2) == pytest.approx((1.0 + 1 / 3) / 2)


def test_verdict_agreement_leaves_out_queries_without_a_verdict():
    a = pd.Series({"q1": 1, "q2": 0, "q3": 1, "q4": np.nan})
    b = pd.Series({"q1": 1, "q2": 1, "q3": np.nan, "q4": 0})
    assert verdict_agreement(a, b) == pytest.approx(0.5)
    assert math.isnan(verdict_agreement(a[["q4"]], b[["q3"]]))


def test_cluster_order_puts_near_duplicate_models_side_by_side():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((400, 12))
    vecs = {"a": X, "m": rng.standard_normal((400, 12)), "b": X + 0.05 * rng.standard_normal((400, 12)),
            "z": rng.standard_normal((400, 8))}
    keys = sorted(vecs)
    cka = pd.DataFrame([[linear_cka(vecs[i], vecs[j]) for j in keys] for i in keys], index=keys, columns=keys)
    order = cluster_order(cka)
    assert sorted(order) == keys
    assert abs(order.index("a") - order.index("b")) == 1


def test_duplicates_finds_one_model_under_two_names_and_nothing_else():
    """First HPC run: slx-v0.1 was all-MiniLM-L6-v2 under another name. The closest distinct pair had CKA 0.94."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 16))
    Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    near = X + 0.25 * rng.standard_normal(X.shape)
    assert 0.9 < linear_cka(X, near) < 0.99
    spec = lambda key, hf_id: EmbeddingSpec(key, hf_id, **FAKE_SPEC)  # noqa: E731
    probe = [(spec("a", "x/a"), X), (spec("copy", "y/copy"), 2 * X @ Q), (spec("near", "z/near"), near),
             (spec("a-512", "x/a"), X)]  # same Hugging Face id: a sensitivity condition, the same model on purpose
    found = duplicates(probe)
    assert [(a, b) for a, b, _ in found] == [("a", "copy"), ("copy", "a-512")]
    assert all(cka == pytest.approx(1.0) for *_, cka in found)

def _retrieve(models):
    ds = make_dataset(40)
    datasets.save(ds, [q["qid"] for q in ds.queries], n=40)
    ds = datasets.load("repliqa")
    retrieve.run_bm25(ds, **QUIET)
    for key, noise in models:
        retrieve.run_embedding(ds, EmbeddingSpec(key, f"fake/{key}", **FAKE_SPEC), HashEncoder(noise=noise, seed=3),
                               **QUIET)
    return ds


def _geometry():
    assert cli.main(["geometry", "--dataset", "repliqa"]) == 0
    return json.loads((config.dataset_dir("repliqa") / "geometry.json").read_text())


MODELS = (("good", 0.0), ("copy", 0.0), ("bad", 0.25))


def test_geometry_compares_every_pair_of_embedding_models(tmp_data):
    ds = _retrieve(MODELS)
    generate.run(ds, FakeLLM(fake_generator, "fake-gen"), **QUIET)
    judge.run(ds, FakeLLM(fake_judge, "fake-judge"), **QUIET)
    score.run_similarity(ds, encoder=lambda t: HashEncoder().encode(t, is_query=False), **QUIET)
    score.write_trials(ds, **QUIET)
    g = _geometry()
    pairs = {frozenset((p["a"], p["b"])): p for p in g["pairs"]}
    assert set(pairs) == {frozenset(("good", "copy")), frozenset(("good", "bad")), frozenset(("copy", "bad"))}
    assert all(g["order"].index(p["a"]) < g["order"].index(p["b"]) for p in g["pairs"]), "a before b in order"
    same = pairs[frozenset(("good", "copy"))]
    assert same["cka"] == pytest.approx(1.0) and same["jaccard"] == 1.0
    assert same["agreement"] == {"fake-gen": 1.0}
    assert all(p["cka"] < 1 for k, p in pairs.items() if "bad" in k)
    assert abs(g["order"].index("good") - g["order"].index("copy")) == 1
    assert "fake-gen" in g["spearman"]
    assert g["chunks"] == len(ds.chunks) and g["k"] == config.K


def test_geometry_before_generation_has_no_verdict_agreement(tmp_data):
    _retrieve(MODELS)
    g = _geometry()
    assert len(g["pairs"]) == 3
    assert all(p["agreement"] == {} for p in g["pairs"]) and g["spearman"] == {}


def test_geometry_refuses_a_run_on_another_corpus(tmp_data):
    _retrieve(MODELS[:2])
    meta_path = config.dataset_dir("repliqa") / "runs" / "copy.meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "corpus_hash": "another"}))
    with pytest.raises(ValueError, match="another corpus"):
        cli.main(["geometry", "--dataset", "repliqa"])
