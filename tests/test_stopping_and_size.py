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


def _three_blocks(moves: dict[str, int | None], n_q=400):
    """Trials of blocks 0, 1 and 2, one generator per key; the value names the block whose verdicts are
    shuffled, so S loses the hit/verdict link from that block on (None: nothing moves)."""
    later = {s.key: 0.4 + 0.05 * i for i, s in enumerate(config.BLOCK_2[:4])}
    out = []
    for i, (gen, block) in enumerate(moves.items()):
        df = _synthetic(n_q, seed=i, quality=QUALITY | later).assign(generator=gen)
        if block is not None:
            b = df.block == block
            df.loc[b, "judge_correct"] = np.random.default_rng(i).permutation(df.loc[b, "judge_correct"].to_numpy())
        out.append(df)
    return pd.concat(out, ignore_index=True)


def test_the_stability_check_reports_each_block_and_decides_nothing():
    df = _three_blocks({"gen-a": None, "gen-b": 1, "gen-c": 2})
    s = stats.stopping_rule(df, n_boot=200).set_index("generator")
    assert (s.n_conditions_0 == 11).all() and (s.n_conditions_1 == 22).all() and (s.n_conditions_2 == 26).all(), \
        "BM25 in; minilm-l12-512 out"
    assert s.loc["gen-a", ["stable_1", "stable_2"]].tolist() == [True, True]
    assert s.loc["gen-b", "delta_1"] < -stats.STOP_DELTA and not s.loc["gen-b", "stable_1"]
    assert s.loc["gen-c", "stable_1"] and s.loc["gen-c", "delta_2"] < -stats.STOP_DELTA and not s.loc["gen-c", "stable_2"]
    assert s.attrs["stable"] == {"after block 1": False, "after block 2": False}
    assert "decision" not in s.attrs and not hasattr(stats, "block_2_decision")
    one = stats.stopping_rule(df[df.generator == "gen-a"], n_boot=200)
    assert one.attrs["stable"] == {"after block 1": True, "after block 2": True}


@pytest.mark.parametrize("s1, s1_half_width, stable", [
    (0.329, 0.049, True), (0.271, 0.049, True), (0.331, 0.049, False), (0.269, 0.049, False), (0.31, 0.051, False)])
def test_a_step_is_stable_only_inside_both_thresholds(monkeypatch, s1, s1_half_width, stable):
    values = {(0,): (0.30, 0.01), (0, 1): (s1, s1_half_width), stats.BLOCKS: (s1, 0.01)}

    def fake(df, metric, n_boot, seed, blocks):
        r, hw = values[tuple(blocks)]
        return {"r_rm": r, "r_rm_ci95": [r - hw, r + hw], "n_conditions": len(blocks)}
    monkeypatch.setattr(stats, "predictive_validity", fake)
    s = stats.stopping_rule(pd.DataFrame({"generator": ["g"]}), n_boot=1)
    assert bool(s.stable_1.item()) is stable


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


def test_sub_question_1_per_block_flags_a_block_outside_the_pooled_ci():
    """Analysis plan §6: block 2's models are all alike, so its S lies far below the pooled S."""
    alike = {s.key: 0.6 for s in config.BLOCK_2[:4]}
    df = _synthetic(400, seed=0, quality=QUALITY | alike)
    out = stats.headroom_by_block(df, n_boot=200).set_index("block")
    pooled = stats.headroom(df, n_boot=200)
    assert out.loc["pooled", "value"] == pooled["spread_S"] and out.loc["pooled", "ci95"] == pooled["spread_ci95"]
    assert out.n_models.tolist() == [25, 10, 11, 4] and (out.scale == "share").all()
    assert out.loc[2, "value"] < out.loc["pooled", "ci95"][0] and not out.loc[2, "inside_pooled_ci"]
    assert out.loc[2, "sd_correctness"] < out.loc[1, "sd_correctness"]
