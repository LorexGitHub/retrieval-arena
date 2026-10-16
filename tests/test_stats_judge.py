import numpy as np
import pandas as pd
import pytest

from arena import judge, stats
from arena.annotate import cohen_kappa


def test_holm_matches_reference():
    # statsmodels multipletests([0.01, 0.04, 0.03, 0.005], method="holm")
    assert stats.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_icc1_extremes():
    assert stats.icc1(np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1.0]])) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert abs(stats.icc1(rng.standard_normal((2000, 5)))) < 0.05


def test_kappa():
    a = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    assert cohen_kappa(a, a) == 1.0
    assert cohen_kappa(a, 1 - a) == -1.0


@pytest.mark.parametrize("text,expected", [
    ('{"correct": true}', True), ('{"correct": false}', False), ("```json\n{\"correct\": true}\n```", True),
    ("The answer is incorrect.", False), ("Correct", True), ("hmm", None)])
def test_parse_correct(text, expected):
    assert judge.parse_correct(text) is expected


def _synthetic(n_q=300, seed=0):
    """Outcome driven by within-query hit plus query difficulty."""
    rng = np.random.default_rng(seed)
    rows = []
    quality = {"m1": 0.9, "m2": 0.7, "m3": 0.5, "bm25": 0.6}
    for q in range(n_q):
        diff = rng.normal()
        for c, pq in quality.items():
            rank = rng.integers(1, 6) if rng.random() < pq else 99
            hit = float(rank <= 5)
            p = 1 / (1 + np.exp(-(-0.5 + 2.0 * hit + diff)))
            rows.append({"query_id": f"q{q}", "condition": c, "kind": "bm25" if c == "bm25" else "embedding",
                         "hit@5": hit, "first_gold_rank": rank if rank <= 5 else np.nan,
                         "mrr@5": 1 / rank if hit else 0.0, "judge_correct": float(rng.random() < p)})
        rows.append({"query_id": f"q{q}", "condition": "oracle", "kind": "anchor",
                     "judge_correct": float(rng.random() < 1 / (1 + np.exp(-(1.5 + diff))))})
        rows.append({"query_id": f"q{q}", "condition": "no_context", "kind": "anchor",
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


def test_saturation_flat_within_topk():
    sat = stats.saturation(_synthetic(600), n_boot=200)
    miss = sat[sat.level == "miss"].iloc[0]
    assert miss.diff_vs_rank1 < -0.2
    assert sat.attrs["saturation_rank"] >= 1


def test_compare_metrics_runs():
    out = stats.compare_metrics(_synthetic(), ["hit@5", "mrr@5"], n_boot=100)
    assert len(out) == 1 and "dR2_within_ci95" in out


def test_annotation_sample_is_stratified_and_spread():
    from arena.annotate import stratified_sample
    df = pd.DataFrame([{"query_id": f"q{q}", "condition": c} for q in range(150) for c in "abcdefghijklm"])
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
