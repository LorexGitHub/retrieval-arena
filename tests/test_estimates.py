"""The pre-registered estimates of review board recommendation 5 (issue 12), on synthetic trials
whose effects are known."""
import numpy as np
import pandas as pd
import pytest

from arena import config, stats

BLOCK_0 = [s.key for s in config.ROSTER]
P_HIT = dict(zip(BLOCK_0, np.linspace(0.45, 0.9, len(BLOCK_0)))) | {"bm25": 0.6}
BEST = BLOCK_0[-1]  # retrieves best, so it answers best when correctness runs through Hit@5


def trials(n_q=1400, beta=0.6, direct=None, explore_beta=None, generator="g1", dataset="repliqa",
           queries_per_doc=1, seed=0):
    """A linear probability model, P(correct) = b_q + beta·hit + direct_c, with b_q ~ U(0.05, 0.2).

    Hit@5 is drawn per trial, independent of b_q, so the within-query risk difference is beta and,
    with `direct`, condition c moves correctness by direct_c beside its Hit@5. The first 150
    queries are the exploration set; `explore_beta` gives them a different beta. Recall@5 equals
    Hit@5 (one gold chunk); MRR@5 and nDCG@5 follow the drawn rank; Hit@10 adds hits drawn independently of correctness; `noise` is a
    metric that carries nothing."""
    rng = np.random.default_rng(seed)
    direct = direct or {}
    conds = list(P_HIT)
    n_c = len(conds)
    base = rng.uniform(0.05, 0.2, n_q)[:, None]
    explore = np.arange(n_q) < config.N_EXPLORATION
    b = np.where(explore, beta if explore_beta is None else explore_beta, beta)[:, None]
    hit = (rng.random((n_q, n_c)) < np.array([P_HIT[c] for c in conds])).astype(float)
    p = base + b * hit + np.array([direct.get(c, 0.0) for c in conds])
    y = (rng.random((n_q, n_c)) < p).astype(float)
    hit10 = np.maximum(hit, rng.random((n_q, n_c)) < 0.3)
    rank = np.where(hit == 1, rng.integers(1, 6, (n_q, n_c)), np.nan)
    qid = np.repeat([f"q{i:04d}" for i in range(n_q)], n_c)
    df = pd.DataFrame({
        "dataset": dataset, "generator": generator, "query_id": qid,
        "document_id": np.repeat([f"d{i // queries_per_doc:04d}" for i in range(n_q)], n_c),
        "exploration": np.repeat(explore, n_c), "condition": np.tile(conds, n_q),
        "kind": [config.condition_kind(c) for c in np.tile(conds, n_q)], "block": 0,
        "hit@1": (rank == 1).astype(float).ravel(), "hit@3": (rank <= 3).astype(float).ravel(),
        "hit@5": hit.ravel(), "recall@5": hit.ravel(), "mrr@5": np.nan_to_num(1 / rank).ravel(),
        "ndcg@5": np.nan_to_num(1 / np.log2(rank + 1)).ravel(),
        "hit@10": hit10.ravel(), "first_gold_rank": rank.ravel(), "noise": rng.random(n_q * n_c),
        "judge_correct": y.ravel()})
    anchors = pd.DataFrame({
        "dataset": dataset, "generator": generator, "query_id": [f"q{i:04d}" for i in range(n_q)] * 2,
        "document_id": [f"d{i // queries_per_doc:04d}" for i in range(n_q)] * 2,
        "exploration": list(explore) * 2, "condition": ["oracle"] * n_q + ["no_context"] * n_q,
        "kind": "anchor", "block": 0,
        "judge_correct": np.r_[rng.random(n_q) < 0.95, rng.random(n_q) < 0.1].astype(float)})
    return pd.concat([df, anchors], ignore_index=True)


def covers(interval, value):
    return interval[0] <= value <= interval[1]


# --------------------------------------------------------------------------- main question

def test_the_risk_difference_recovers_beta():
    rd = stats.risk_difference(trials(), n_boot=500)
    assert covers(rd["ci95"], 0.6)
    assert rd["n_queries"] == 1250 and rd["n_conditions"] == 11 and rd["query_set"] == "confirmation"


def test_main_question_estimates_use_only_the_confirmation_queries_unless_all_are_asked_for():
    df = trials(explore_beta=0.0)
    assert covers(stats.risk_difference(df, n_boot=300)["ci95"], 0.6)
    every = stats.risk_difference(df, query_set="all", n_boot=300)
    assert every["n_queries"] == 1400 and not covers(every["ci95"], 0.6)
    assert stats.metric_comparison(df, n_boot=100)["n_queries"].eq(1250).all()
    assert stats.bridge(df, n_boot=100).attrs["n_queries"] == 1250


def test_within_query_auc_is_one_for_the_outcome_itself_and_one_half_for_noise():
    df = trials(n_q=600)
    df["outcome_copy"] = df.judge_correct
    out = stats.metric_comparison(df, metrics=("hit@5", "outcome_copy", "noise"), n_boot=300).set_index("metric")
    assert out.loc["outcome_copy", "auc"] == 1.0
    assert covers(out.loc["noise", "auc_ci95"], 0.5)
    assert out.loc["hit@5", "auc"] > 0.7


def test_every_metric_is_contrasted_with_hit5_wherever_it_stands():
    df = trials(n_q=400)
    first = stats.metric_comparison(df, n_boot=100).set_index("metric")
    moved = stats.metric_comparison(df, metrics=("mrr@5", "hit@5"), n_boot=100).set_index("metric")
    assert moved.loc["mrr@5", "diff_vs_hit5"] == first.loc["mrr@5", "diff_vs_hit5"]
    assert pd.isna(moved.loc["hit@5", "diff_vs_hit5"])
    with pytest.raises(ValueError, match="hit@5"):
        stats.metric_comparison(df, metrics=("mrr@5", "ndcg@5"), n_boot=10)


def test_the_metric_contrasts_against_hit5_follow_the_decision_rule():
    out = stats.metric_comparison(trials(), n_boot=300).set_index("metric")
    assert list(out.index) == ["hit@1", "hit@3", "hit@5", "mrr@5", "ndcg@5", "recall@5", "hit@10"]
    assert out.loc[["hit@1", "hit@3"], "diff_vs_hit5"].notna().all(), "Hit@1 and Hit@3 are contrasted with Hit@5"
    recall = out.loc["recall@5"]
    assert recall.diff_vs_hit5 == 0 and recall.diff_ci95 == [0.0, 0.0] and recall.verdict == "equivalent"
    hit10 = out.loc["hit@10"]  # its extra hits carry no correctness, so it predicts worse than Hit@5
    assert hit10.diff_ci95[1] < 0 and hit10.verdict == "inconclusive"
    assert pd.isna(out.loc["hit@5", "diff_vs_hit5"]) and pd.isna(out.loc["hit@5", "verdict"])


def test_the_bridge_holds_hit5_fixed_against_the_observed_best():
    worst, other = BLOCK_0[0], BLOCK_0[2]
    br = stats.bridge(trials(direct={worst: 0.1}), n_boot=500).set_index("model")
    assert br.attrs["reference"] == BEST and len(br) == 9 and BEST not in br.index
    assert covers(br.attrs["hit_coef_ci95"], 0.6)
    assert br.loc[other, "share"] == pytest.approx(1.0, abs=0.15)
    assert br.loc[worst, "adjusted"] == pytest.approx(0.1, abs=0.06)


def test_the_bridge_intervals_cover_the_true_effects_in_about_95_percent_of_draws():
    """Through Hit@5 alone, a model's effect against the reference is beta·(P(hit)_c − P(hit)_ref)
    and the share explained is 1; a direct effect of 0.05 for the worst model stays after holding
    Hit@5 fixed. The reference is the observed best, so the truth is taken against it. Over 40
    synthetic runs, each 95 % interval misses the truth at most 6 times."""
    worst = BLOCK_0[0]
    hits = dict.fromkeys(["rd", "total", "adjusted", "share", "other_share"], 0)
    for seed in range(40):
        br = stats.bridge(trials(n_q=750, direct={worst: 0.05}, seed=100 + seed), n_boot=200, seed=seed)
        br = br.set_index("model")
        ref = br.attrs["reference"]
        total = 0.6 * (P_HIT[worst] - P_HIT[ref]) + 0.05
        other = BLOCK_0[1]
        rd = stats.risk_difference(trials(n_q=750, seed=100 + seed), n_boot=200, seed=seed)["ci95"]
        hits["rd"] += covers(rd, 0.6)
        hits["total"] += covers(br.loc[worst, "total_ci95"], total)
        hits["adjusted"] += covers(br.loc[worst, "adjusted_ci95"], 0.05)
        hits["share"] += covers(br.loc[worst, "share_ci95"], 1 - 0.05 / total)
        hits["other_share"] += covers(br.loc[other, "share_ci95"], 1.0)
    assert min(hits.values()) >= 34, hits


def test_the_share_explained_is_withheld_below_four_standard_errors():
    """Freedman et al. (1992): the share is reported only where the total effect is ≥ 4 SE."""
    br = stats.bridge(trials(n_q=400), n_boot=300).set_index("model")
    small = br[~br.freedman]
    assert len(small) and small.share.isna().all()
    big = br[br.freedman]
    assert (big.total.abs() >= 4 * big.total_se).all() and big.share.notna().all()


def test_the_document_bootstrap_resamples_documents():
    df = trials(queries_per_doc=4)
    rd = stats.risk_difference(df, cluster="document", n_boot=500)
    assert rd["cluster"] == "document" and rd["n_clusters"] == 1250 // 4 + 1 and covers(rd["ci95"], 0.6)
    single = trials(n_q=400)
    single["document_id"] = single.query_id
    by_doc = stats.risk_difference(single, cluster="document", n_boot=200)
    assert by_doc["ci95"] == stats.risk_difference(single, n_boot=200)["ci95"]


def test_the_document_bootstrap_needs_document_ids():
    df = trials(n_q=300).drop(columns="document_id")
    with pytest.raises(ValueError, match="document"):
        stats.risk_difference(df, cluster="document", n_boot=10)


def test_the_replication_prediction_reads_the_difference_per_generator():
    df = pd.concat([trials(beta=0.6, generator="smaller", seed=1),
                    trials(beta=0.3, generator="smaller", dataset="mirage", seed=2),
                    trials(beta=0.3, generator="same", seed=3),
                    trials(beta=0.3, generator="same", dataset="mirage", seed=4),
                    trials(beta=0.3, generator="larger", seed=5),
                    trials(beta=0.6, generator="larger", dataset="mirage", seed=6)], ignore_index=True)
    rep = stats.replication(df, n_boot=300).set_index("generator")
    assert rep.verdict.to_dict() == {"smaller": "confirmed", "same": "inconclusive", "larger": "contradicted"}
    assert covers(rep.loc["smaller", "ci95"], -0.3)
    # P(correct | miss) is the query's base rate, U(0.05, 0.2); No-Context is drawn at 0.1
    assert rep.repliqa_p_correct_miss.between(0.1, 0.15).all() and rep.mirage_no_context.between(0.07, 0.13).all()


# --------------------------------------------------------------------------- model comparison

def test_nine_contrasts_against_the_best_recover_the_gaps():
    out = stats.vs_best(trials(), n_perm=2000, n_boot=500).set_index("model")
    assert len(out) == 9 and out.reference.eq(BEST).all() and out.n.eq(1400).all()
    for m, r in out.iterrows():
        assert covers(r.ci95, 0.6 * (P_HIT[m] - P_HIT[BEST]))
    assert out.p_holm.tolist() == pytest.approx(stats.holm(out.p.tolist()))
    assert out.loc[BLOCK_0[0], "verdict"] == "worse"


def test_the_minimum_detectable_difference_is_stated():
    """At the board's SD 0.51 and n = 700, 9 Holm contrasts at 80% power detect about 0.070."""
    assert stats.minimum_detectable_difference(0.51, 700) == pytest.approx(0.070, abs=0.001)
    out = stats.vs_best(trials(), n_perm=200, n_boot=100)
    assert out.mdd.tolist() == pytest.approx([stats.minimum_detectable_difference(s, 1400) for s in out.sd_diff])


def test_two_models_that_answer_alike_are_equivalent():
    df = trials()
    best = df[df.condition == BEST].set_index("query_id")
    twin = BLOCK_0[-2]
    df.loc[df.condition == twin, "judge_correct"] = best.loc[df.loc[df.condition == twin, "query_id"],
                                                             "judge_correct"].to_numpy()
    out = stats.vs_best(df, n_perm=200, n_boot=300).set_index("model")
    assert out.loc[twin if twin in out.index else BEST, "verdict"] == "equivalent"


def test_the_45_pair_matrix_is_description_only():
    out = stats.pair_matrix(trials(), n_boot=300)
    assert len(out) == 45 and not {"p", "p_holm", "verdict"} & set(out.columns)
    covered = [covers(r.ci95, 0.6 * (P_HIT[r.A] - P_HIT[r.B])) for r in out.itertuples()]
    assert sum(covered) >= 40  # 95 % intervals: about 2 of 45 miss


def _with_blocks_1_and_2(df):
    """Adds a block-1 and a block-2 model that answer every query correctly, and minilm-l12-512 doing
    the same: the analyses must take the first two and leave the sensitivity condition out."""
    extra = df[df.condition == BEST].copy()
    for key, block in (("minilm-l12-512", 0), (config.BLOCK_1[0].key, 1), (config.BLOCK_2[0].key, 2)):
        e = extra.assign(condition=key, kind=config.condition_kind(key), block=block, judge_correct=1.0)
        df = pd.concat([df, e], ignore_index=True)
    return df


def test_model_comparison_takes_every_block_and_leaves_the_sensitivity_condition_out():
    """Ticket 22: blocks 0, 1 and 2 enter the main question, the metric comparison and vs_best."""
    df = _with_blocks_1_and_2(trials(n_q=300))
    b1, b2 = config.BLOCK_1[0].key, config.BLOCK_2[0].key
    vb = stats.vs_best(df, n_perm=50, n_boot=50)
    assert set(vb.model) | set(vb.reference) == set(BLOCK_0) | {b1, b2}
    assert len(vb) == len(BLOCK_0) + 1, "one contrast per embedding model except the best"
    assert vb.p_holm.tolist() == pytest.approx(stats.holm(vb.p.tolist())), "Holm over the whole family"
    assert stats.bridge(df, n_boot=50).attrs["reference"] in {b1, b2}
    assert set(stats.metric_comparison(df, n_boot=50).n_conditions) == {13}
    assert stats.risk_difference(df, n_boot=50)["n_conditions"] == 13


def test_pre_registered_on_block_0_reproduces_the_scope_before_ticket_22():
    base = trials(n_q=300)
    both = _with_blocks_1_and_2(base)
    old = stats.pre_registered(base, n_boot=50, n_perm=50)[("repliqa", "g1")]
    new = stats.pre_registered(both, n_boot=50, n_perm=50, blocks=(0,))[("repliqa", "g1")]
    assert new["risk_difference"] == old["risk_difference"]
    pd.testing.assert_frame_equal(new["vs_best"], old["vs_best"])
    pd.testing.assert_frame_equal(new["metric_comparison"], old["metric_comparison"])


# --------------------------------------------------------------------------- the whole set

def test_every_estimate_is_reported_per_generator_and_per_dataset():
    df = pd.concat([trials(n_q=500, beta=b, generator=g, dataset=d, seed=s)
                    for s, (g, d, b) in enumerate([("g1", "repliqa", 0.6), ("g2", "repliqa", 0.4),
                                                   ("g1", "mirage", 0.5), ("g2", "mirage", 0.3)])])
    out = stats.pre_registered(df, n_boot=200, n_perm=200)
    assert set(out) == {("repliqa", "g1"), ("repliqa", "g2"), ("mirage", "g1"), ("mirage", "g2")}
    for (d, g), b in {("repliqa", "g1"): 0.6, ("repliqa", "g2"): 0.4, ("mirage", "g1"): 0.5,
                      ("mirage", "g2"): 0.3}.items():
        est = out[(d, g)]
        assert covers(est["risk_difference"]["ci95"], b)
        assert est["risk_difference"]["n_queries"] == 350 and est["risk_difference_all"]["n_queries"] == 500
        assert est["risk_difference_documents"]["cluster"] == "document"
        assert est["vs_best"].n.eq(500).all() and est["vs_best_confirmation"].n.eq(350).all()
        assert len(est["pair_matrix"]) == 45
        assert est["vs_best"].p_holm.tolist() == pytest.approx(stats.holm(est["vs_best"].p.tolist()))
        assert set(est) == {"risk_difference", "risk_difference_all", "risk_difference_documents",
                            "metric_comparison", "metric_comparison_all", "bridge", "bridge_all",
                            "vs_best", "vs_best_confirmation", "pair_matrix"}


def test_a_dataset_without_document_ids_has_no_document_row():
    df = trials(n_q=300, dataset="mirage")
    df["document_id"] = None
    assert stats.pre_registered(df, n_boot=20, n_perm=20)[("mirage", "g1")]["risk_difference_documents"] is None
