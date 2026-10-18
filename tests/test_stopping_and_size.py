"""The stopping rule (spec amendments §4.3) and the size ladders (§5)."""
import numpy as np
import pandas as pd
import pytest

from arena import config, stats

from .test_stats_judge import _synthetic

MODELS = config.ROSTER + config.BLOCK_1
SIZES = {s.key: s.n_parameters for s in MODELS}
# P(hit) rises with size, so the ladders and the scatter have a direction to find
BY_SIZE = {k: 0.4 + 0.5 * i / (len(SIZES) - 1) for i, k in enumerate(sorted(SIZES, key=SIZES.get))}
QUALITY = BY_SIZE | {"bm25": 0.6, "minilm-l12-512": 0.95}


def _trials(generators: dict[str, bool], n_q=400):
    """Trials of one dataset, one generator per key. Where the value is True, the generator's
    verdicts on block 1 are shuffled, so S₁ loses the hit/verdict link that S₀ has."""
    out = []
    for i, (gen, moves) in enumerate(generators.items()):
        df = _synthetic(n_q, seed=i, quality=QUALITY).assign(generator=gen)
        if moves:
            b1 = df.block == 1
            df.loc[b1, "judge_correct"] = np.random.default_rng(i).permutation(df.loc[b1, "judge_correct"].to_numpy())
        out.append(df)
    return pd.concat(out, ignore_index=True)


def _s(*rows):
    """A fixture S table: one (S0, S1, half-width of S1's CI) per generator."""
    return pd.DataFrame([{"generator": f"g{i}", "S0": s0, "S1": s1, "S1_ci95": [s1 - hw, s1 + hw]}
                         for i, (s0, s1, hw) in enumerate(rows)])


@pytest.mark.parametrize("rows, decision", [
    ([(0.30, 0.329, 0.049)], "stop"),
    ([(0.30, 0.271, 0.049)], "stop"),
    ([(0.30, 0.331, 0.049)], "run block 2"),
    ([(0.30, 0.269, 0.049)], "run block 2"),
    ([(0.30, 0.31, 0.051)], "run block 2"),
    ([(0.30, 0.31, 0.02), (0.25, 0.25, 0.02), (0.40, 0.44, 0.02)], "run block 2"),
    ([(0.30, 0.31, 0.02), (0.25, 0.25, 0.02), (0.40, 0.42, 0.02)], "stop"),
])
def test_the_rule_stops_only_inside_both_thresholds_for_every_generator(rows, decision):
    assert stats.block_2_decision(_s(*rows)) == decision


def test_one_generator_whose_s_still_moves_runs_block_2():
    df = _trials({"gen-a": False, "gen-b": True})
    s = stats.stopping_rule(df, n_boot=200).set_index("generator")
    assert s.attrs["decision"] == "run block 2"
    assert (s.n_conditions_0 == 11).all() and (s.n_conditions_1 == 22).all(), "BM25 in; minilm-l12-512 out"
    assert abs(s.loc["gen-a", "delta"]) < stats.STOP_DELTA and s.loc["gen-a", "S1_half_width"] < stats.STOP_HALF_WIDTH
    assert s.loc["gen-b", "delta"] < -stats.STOP_DELTA
    assert stats.stopping_rule(df[df.generator == "gen-a"], n_boot=200).attrs["decision"] == "stop"


LADDERS = {"bge-en-v1.5": ["bge-small", "bge-base", "bge-large"], "all-MiniLM": ["minilm-l6", "minilm-l12"],
           "Qwen3-Embedding": ["qwen3-0.6b", "qwen3-4b", "qwen3-8b"]}


def test_ladders_group_by_family_order_by_size_and_give_one_line_per_generator():
    df = _trials({"gen-a": False, "gen-b": False}, n_q=200)
    points, steps = stats.size_ladders(df, n_perm=200, n_boot=200)
    for gen in ("gen-a", "gen-b"):
        p = points[points.generator == gen]
        assert {f: g.condition.tolist() for f, g in p.groupby("family", sort=False)} == LADDERS
        assert p.log10_size.tolist() == pytest.approx(np.log10([SIZES[c] for c in p.condition]).tolist())
        s = steps[steps.generator == gen]
        assert list(zip(s.B, s.A)) == [(a, b) for m in LADDERS.values() for a, b in zip(m, m[1:])]
        assert s.p_holm.tolist() == pytest.approx(stats.holm(s.p.tolist())), "Holm over the five steps"
        assert (s.note != "").tolist() == [f == "all-MiniLM" for f in s.family]
    qwen = points[(points.generator == "gen-a") & (points.family == "Qwen3-Embedding")]
    assert qwen.share.is_monotonic_increasing and qwen.judge_correct.is_monotonic_increasing
    lo, hi = qwen.share_ci95.iloc[0]
    assert lo < qwen.share.iloc[0] < hi


def test_the_scatter_covers_every_embedding_model_with_spearman_per_generator():
    df = _trials({"gen-a": False, "gen-b": False}, n_q=200)
    sc = stats.size_scatter(df)
    assert sc.groupby("generator").condition.agg(set).to_dict() == {g: set(SIZES) for g in ("gen-a", "gen-b")}
    assert {g: r["n"] for g, r in sc.attrs["spearman"].items()} == {"gen-a": 21, "gen-b": 21}
    assert all(r["rho"] > 0.5 for r in sc.attrs["spearman"].values())
