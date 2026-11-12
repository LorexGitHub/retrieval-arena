"""The check across generators, the headroom rule and the claims table (spec amendments §2.3)."""
import numpy as np
import pandas as pd
import pytest

from arena import config, stats

from .test_stats_judge import _synthetic

BLOCK_0 = [s.key for s in config.ROSTER]
RISING = {k: 0.05 + 0.1 * i for i, k in enumerate(BLOCK_0)} | {"bm25": 0.6}  # P(hit) along the roster
FALLING = dict(zip(BLOCK_0, reversed([RISING[k] for k in BLOCK_0]))) | {"bm25": 0.6}


def _generator(name, quality=RISING, n_q=200, seed=0):
    return _synthetic(n_q, seed, quality).assign(generator=name)


def test_identical_rankings_give_tau_1_and_pass_the_check():
    a = _generator("gen-a")
    out = stats.ranking_agreement(pd.concat([a, a.assign(generator="gen-b")]), n_boot=200)
    assert len(out) == 1
    r = out.iloc[0]
    assert (r.A, r.B, r.n_queries) == ("gen-a", "gen-b", 200)
    assert r.tau == pytest.approx(1) and r.tau_ci95[0] > 0
    assert out.attrs["alike"]


def test_reversed_rankings_fail_the_check():
    a = _generator("gen-a")
    df = pd.concat([a, a.assign(generator="gen-b"), _generator("gen-c", FALLING, seed=1)])
    out = stats.ranking_agreement(df, n_boot=200).set_index(["A", "B"])
    assert list(out.index) == [("gen-a", "gen-b"), ("gen-a", "gen-c"), ("gen-b", "gen-c")]
    assert out.loc[("gen-a", "gen-b"), "tau_ci95"][0] > 0
    assert out.loc[("gen-a", "gen-c"), "tau"] < 0 and out.loc[("gen-a", "gen-c"), "tau_ci95"][1] < 0
    assert not out.attrs["alike"], "one pair below 0 fails the whole check"


def test_only_embedding_models_are_ranked():
    """BM25, the anchors and minilm-l12-512 rank in reverse for gen-b; τ stays 1. Block 1 is ranked
    (ticket 22), and gen-b leaves it as gen-a has it."""
    a = _generator("gen-a", RISING | {"minilm-l12-512": 0.95, "qwen3-4b": 0.95})
    b = a.assign(generator="gen-b")
    others = ~b.condition.isin(BLOCK_0 + ["qwen3-4b"])
    b.loc[others, "judge_correct"] = 1 - b.loc[others, "judge_correct"]
    assert stats.ranking_agreement(pd.concat([a, b]), n_boot=50).tau.item() == pytest.approx(1)


def _low_headroom(n_q=150, seed=0):
    """No-Context is correct on 60% of queries, so the headroom is about 0.23 [0.13, 0.34]."""
    df = _synthetic(n_q, seed, RISING)
    nc = df.condition == "no_context"
    df.loc[nc, "judge_correct"] = (np.random.default_rng(seed).random(nc.sum()) < 0.6).astype(float)
    return df


def test_enough_headroom_keeps_the_shares():
    h = stats.headroom(_synthetic(300, quality=RISING), n_boot=200)
    assert h["headroom_ci95"][0] >= stats.MIN_HEADROOM
    assert h["shares_reportable"]


def test_too_little_headroom_answers_in_correctness_points():
    """The lower bound decides, not the point estimate."""
    h = stats.headroom(_low_headroom(), n_boot=200)
    assert h["headroom_ci95"][0] < stats.MIN_HEADROOM < h["headroom"]
    assert not h["shares_reportable"]
    q = [h["mean"][c] for c in BLOCK_0]
    assert (h["mean"][h["best"]], h["mean"][h["worst"]]) == (max(q), min(q))
    assert h["spread_points"] == pytest.approx(max(q) - min(q))
    assert h["spread_points_ci95"][0] > stats.SESOI
    assert h["spread_points_vs_sesoi"] == "above"


def test_a_negative_headroom_still_names_best_and_worst_by_correctness():
    """No-Context beats the Oracle, so the order of the shares flips; the points keep their order."""
    df = _low_headroom()
    df.loc[df.condition == "no_context", "judge_correct"] = 1.0
    h = stats.headroom(df, n_boot=50)
    assert h["headroom"] < 0 and not h["shares_reportable"]
    q = [h["mean"][c] for c in BLOCK_0]
    assert (h["mean"][h["best"]], h["mean"][h["worst"]]) == (max(q), min(q))


@pytest.mark.parametrize("gained, verdict", [(0, "below"), (8, "inconclusive")])
def test_the_spread_in_points_is_read_against_the_sesoi(gained, verdict):
    """Every embedding model answers as the first does, but the last gets `gained` more of 150 queries right."""
    df = _low_headroom()
    emb = df.condition.isin(BLOCK_0)
    first = df[df.condition == BLOCK_0[0]].set_index("query_id").judge_correct
    df.loc[emb, "judge_correct"] = df.loc[emb, "query_id"].map(first).to_numpy()
    last_wrong = df.index[(df.condition == BLOCK_0[-1]) & (df.judge_correct == 0)]
    df.loc[last_wrong[:gained], "judge_correct"] = 1.0
    h = stats.headroom(df, n_boot=200)
    assert h["spread_points"] == pytest.approx(gained / 150)
    assert h["spread_points_vs_sesoi"] == verdict


@pytest.fixture
def three_generators(monkeypatch):
    monkeypatch.setattr(config, "GENERATORS", ("gen-a", "gen-b", "gen-c"))


def test_a_claim_holds_only_if_it_holds_for_every_generator(three_generators):
    t = stats.claims_table({
        "Hit@5 predicts correctness within queries": {"gen-a": True, "gen-b": np.True_, "gen-c": True},
        "bge-large beats minilm-l6": {"gen-a": True, "gen-b": False, "gen-c": np.False_},
    })
    assert list(t.columns) == ["gen-a", "gen-b", "gen-c", "holds", "fails_for"]
    assert t.holds.to_dict() == {"Hit@5 predicts correctness within queries": True,
                                 "bge-large beats minilm-l6": False}
    assert t.fails_for.to_dict() == {"Hit@5 predicts correctness within queries": [],
                                     "bge-large beats minilm-l6": ["gen-b", "gen-c"]}


def test_a_generator_without_a_result_fails_the_claim(three_generators):
    t = stats.claims_table({"bm25 beats every embedding model": {"gen-a": True, "gen-c": True}})
    assert not t.holds.item() and t.fails_for.item() == ["gen-b"]


def test_a_claim_for_an_unconfigured_generator_is_refused(three_generators):
    with pytest.raises(ValueError, match="gen-z"):
        stats.claims_table({"c": {"gen-a": True, "gen-b": True, "gen-c": True, "gen-z": True}})
