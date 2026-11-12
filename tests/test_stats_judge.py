import numpy as np
import pandas as pd
import pytest

from arena import config, judge, stats
from arena.annotate import krippendorff_alpha


def test_holm_matches_reference():
    # statsmodels multipletests([0.01, 0.04, 0.03, 0.005], method="holm")
    assert stats.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_icc1_extremes():
    assert stats.icc1(np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1.0]])) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert abs(stats.icc1(rng.standard_normal((2000, 5)))) < 0.05


def test_alpha_extremes():
    a = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    assert krippendorff_alpha(np.c_[a, a]) == 1.0
    assert krippendorff_alpha(np.c_[a, 1 - a]) == pytest.approx(1 - 15 * 8 / 64)  # every pair disagrees


@pytest.mark.parametrize("text,expected", [
    ('{"correct": true}', True), ('{"correct": false}', False), ("```json\n{\"correct\": true}\n```", True),
    ("The answer is incorrect.", False), ("Correct", True), ("hmm", None)])
def test_parse_correct(text, expected):
    assert judge.parse_correct(text) is expected


def _synthetic(n_q=300, seed=0, quality=None):
    """Outcome driven by within-query hit plus query difficulty; `quality` = P(hit) per condition."""
    rng = np.random.default_rng(seed)
    rows = []
    quality = quality or {"m1": 0.9, "m2": 0.7, "m3": 0.5, "bm25": 0.6}
    for q in range(n_q):
        diff = rng.normal()
        for c, pq in quality.items():
            rank = rng.integers(1, 6) if rng.random() < pq else 99
            hit = float(rank <= 5)
            p = 1 / (1 + np.exp(-(-0.5 + 2.0 * hit + diff)))
            rows.append({"query_id": f"q{q}", "condition": c, "kind": config.condition_kind(c),
                         "block": config.block_of(c),
                         "hit@5": hit, "first_gold_rank": rank if rank <= 5 else np.nan,
                         "mrr@5": 1 / rank if hit else 0.0, "judge_correct": float(rng.random() < p)})
        rows.append({"query_id": f"q{q}", "condition": "oracle", "kind": "anchor", "block": 0,
                     "judge_correct": float(rng.random() < 1 / (1 + np.exp(-(1.5 + diff))))})
        rows.append({"query_id": f"q{q}", "condition": "no_context", "kind": "anchor", "block": 0,
                     "judge_correct": float(rng.random() < 0.05)})
    return pd.DataFrame(rows)


def test_predictive_validity_finds_within_effect():
    df = _synthetic()
    pv = stats.predictive_validity(df, "hit@5", n_boot=200)
    assert pv["r_rm"] > 0.2 and pv["r_rm_ci95"][0] > 0
    assert pv["beta_within"] > 0.2
    assert pv["P(correct|hit)-P(correct|miss)"] > 0.2


def test_pairwise_orders_models():
    df = _synthetic()
    pw = stats.pairwise(df, n_perm=2000, n_boot=500)
    r = pw[(pw.A == "m1") & (pw.B == "m3")].iloc[0]
    assert r.mean_diff > 0 and r.verdict == "A better"


def test_headroom_shares_between_anchors():
    h = stats.headroom(_synthetic(), n_boot=200)
    assert 0 < h["share"]["m3"] < h["share"]["m1"]
    assert h["best"] == "m1" and h["worst"] == "m3"
    assert h["spread_ci95"][0] > 0


BLOCK_0 = sorted(s.key for s in config.ROSTER)


def _with_minilm_l12_512(n_q=100):
    """The 10 block-0 models, BM25 and minilm-l12-512, which here retrieves best of all."""
    quality = {s.key: 0.5 + 0.03 * i for i, s in enumerate(config.ROSTER)} | {"bm25": 0.6, "minilm-l12-512": 0.95}
    return _synthetic(n_q, quality=quality)


def test_minilm_l12_512_stays_out_of_every_confirmatory_analysis():
    """Board step 3: the 9 contrasts and the 45 pairs keep the 10 block-0 models, the correlations
    keep the 11 retriever conditions, and neither the spread S nor saturation sees the condition."""
    df = _with_minilm_l12_512()
    assert stats.embedding_conditions(df) == BLOCK_0
    assert stats.retriever_conditions(df) == sorted(BLOCK_0 + ["bm25"])
    pm = stats.pair_matrix(df, n_boot=100)
    assert len(pm) == 45 and "minilm-l12-512" not in set(pm.A) | set(pm.B)
    vb = stats.vs_best(df, n_perm=200, n_boot=100)
    assert len(vb) == 9 and "minilm-l12-512" not in set(vb.model) | set(vb.reference)
    assert stats.predictive_validity(df, "hit@5", n_boot=50)["n_conditions"] == 11
    h = stats.headroom(df, n_boot=50)
    assert "minilm-l12-512" not in h["share"] and h["best"] != "minilm-l12-512"
    assert stats.saturation(df, n_boot=20).n_trials.sum() == 11 * 100


def test_every_block_enters_every_analysis_but_the_sensitivity_condition_does_not():
    """Decision of 2026-11-06 (ticket 22): the contrasts, the pairs, the retriever conditions, the
    spread and saturation take blocks 0, 1 and 2; minilm-l12-512 stays out."""
    later = [config.BLOCK_1[0].key, config.BLOCK_2[0].key]
    quality = {s.key: 0.5 + 0.03 * i for i, s in enumerate(config.ROSTER)} | {"bm25": 0.6}
    df = _synthetic(400, quality=quality | {k: 0.95 for k in later} | {"minilm-l12-512": 0.99})
    assert set(df.loc[df.condition.isin(later), "block"]) == {1, 2}
    emb = sorted(BLOCK_0 + later)
    assert stats.embedding_conditions(df) == emb
    assert stats.retriever_conditions(df) == sorted(emb + ["bm25"])
    assert len(stats.pair_matrix(df, n_boot=50)) == len(emb) * (len(emb) - 1) // 2
    assert stats.vs_best(df, n_perm=100, n_boot=50).reference.iloc[0] in later
    assert stats.predictive_validity(df, "hit@5", n_boot=50)["n_conditions"] == len(emb) + 1
    assert stats.predictive_validity(df, "hit@5", n_boot=50, blocks=(0,))["n_conditions"] == 11
    assert stats.headroom(df, n_boot=50)["best"] in later
    assert stats.saturation(df, n_boot=20).n_trials.sum() == (len(emb) + 1) * 400


RANK_EFFECT = {1: 0.0, 2: -0.05, 3: -0.10, 4: -0.15, 5: -0.20, "miss": -0.60}


def _rank_effects(n_q=4000, seed=0):
    """Correctness = query base + rank effect. Queries that are hard to retrieve get more misses and
    later hits, as on the test run, so the query mean is dominated by misses where hits are late."""
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_q):
        base, retrievable = rng.uniform(0.65, 0.95), rng.random()
        for c in BLOCK_0 + ["bm25"]:
            rank = 1 + rng.binomial(4, 1 - retrievable) if rng.random() < 0.1 + 0.85 * retrievable else None
            p = base + RANK_EFFECT[rank or "miss"]
            rows.append({"query_id": f"q{q}", "condition": c, "kind": config.condition_kind(c),
                         "block": 0, "first_gold_rank": rank or np.nan,
                         "judge_correct": float(rng.random() < p)})
    return pd.DataFrame(rows)


def test_saturation_recovers_rank_effects_when_misses_cluster_in_queries():
    sat = stats.saturation(_rank_effects(), n_boot=20).set_index("level")
    assert sat.diff_vs_rank1.to_dict() == pytest.approx(RANK_EFFECT, abs=0.04)


def test_minilm_l12_512_is_reported_on_one_line_against_minilm_l12():
    """Board step 3: the within-model contrast, P(hit) 0.5 at 128 tokens against 0.9 at 512."""
    df = _synthetic(300, quality={"minilm-l12": 0.5, "minilm-l12-512": 0.9, "bm25": 0.6})
    out = stats.sensitivity(df, n_boot=500)
    assert len(out) == 1
    r = out.iloc[0]
    assert (r.condition, r.base, r.n_queries) == ("minilm-l12-512", "minilm-l12", 300)
    assert r["hit@5_base"] == pytest.approx(0.5, abs=0.07) and r["hit@5"] == pytest.approx(0.9, abs=0.07)
    lo, hi = r["hit@5_diff_ci95"]
    assert lo < 0.4 < hi
    assert r["judge_correct_diff_ci95"][0] > 0
    assert stats.sensitivity(_synthetic(50)).empty


def test_saturation_flat_within_topk():
    sat = stats.saturation(_synthetic(600), n_boot=200)
    miss = sat[sat.level == "miss"].iloc[0]
    assert miss.diff_vs_rank1 < -0.2
    assert sat.attrs["saturation_rank"] >= 1


def test_annotation_sample_is_stratified_and_spread():
    from arena.annotate import stratified_sample
    df = pd.DataFrame([{"query_id": f"q{q}", "condition": c, "generator": "g"}
                       for q in range(150) for c in "abcdefghijklm"])
    s = stratified_sample(df, 120, 1)
    assert len(s) == 120 and s.query_id.is_unique
    assert s.condition.value_counts().max() - s.condition.value_counts().min() <= 1


def test_complete_logs_how_many_queries_it_drops(caplog):
    w = pd.DataFrame({"a": [1.0, None, 0.0, 1.0], "b": [1.0, 1.0, None, 0.0]}, index=["q1", "q2", "q3", "q4"])
    with caplog.at_level("WARNING", logger="arena.stats"):
        out = stats.complete(w)
    assert list(out.index) == ["q1", "q4"]
    assert "dropped 2 of 4 queries" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="arena.stats"):
        stats.complete(out)
    assert caplog.text == ""
