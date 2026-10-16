import math

import numpy as np
import pytest

from arena import metrics
from arena.retrieve import rank_exact


def test_single_gold_rank_two():
    m = metrics.retrieval_metrics(["a", "g", "b", "c", "d"], {"g"}, 5)
    assert m["hit@5"] == 1 and m["mrr@5"] == 0.5
    assert m["ndcg@5"] == pytest.approx(1 / math.log2(3))
    assert m["precision@5"] == pytest.approx(0.2) and m["recall@5"] == 1


def test_multi_gold_ndcg_uses_ideal_for_all_gold():
    m = metrics.retrieval_metrics(["g1", "x", "g2"], {"g1", "g2"}, 3)
    ideal = 1 + 1 / math.log2(3)
    assert m["ndcg@3"] == pytest.approx((1 + 1 / math.log2(4)) / ideal)
    assert m["recall@3"] == 1 and m["gold_found@3"] == 2


def test_precision_divides_by_k_even_if_fewer_returned():
    assert metrics.retrieval_metrics(["g"], {"g"}, 5)["precision@5"] == pytest.approx(0.2)


def test_miss_and_cutoff():
    m = metrics.retrieval_metrics(["a", "b", "c", "d", "e", "g"], {"g"}, 5)
    assert m["hit@5"] == 0 and m["mrr@5"] == 0 and m["ndcg@5"] == 0
    assert metrics.first_gold_rank(["a", "b", "c", "d", "e", "g"], {"g"}) == 6


def test_answer_metrics():
    refs = ["Suriname and French Guiana", "the Eiffel Tower"]
    assert metrics.exact_match("Eiffel tower.", refs) == 1
    assert metrics.containment("It is the Eiffel Tower in Paris", refs) == 1
    assert metrics.containment("French Guiana", refs) == 0
    assert metrics.token_recall("French Guiana", refs) == pytest.approx(2 / 3)
    assert metrics.rouge_l_f1("Eiffel Tower", refs) == pytest.approx(1.0)
    assert metrics.is_abstention("I don't know.") and metrics.is_abstention("")
    assert not metrics.is_abstention("Paris")


def test_abstention_catches_refusals_that_point_at_the_context():
    for answer in ("The provided text does not mention anyone named John Stevens or his specific beliefs.",
                   'The provided text does not contain information about the "Grandview Players".',
                   "The context doesn't specify which high court ruling.",
                   "The provided text does not mention Dr. Henry Kim"):
        assert metrics.is_abstention(answer), answer
    assert not metrics.is_abstention("The ruling does not mention costs; it protected Willow Park.")


def test_rank_exact_ties_broken_by_chunk_id():
    docs = np.array([[1.0, 0], [1.0, 0], [0, 1.0], [1.0, 0]], np.float32)
    ids = ["c", "a", "z", "b"]
    (ranked, scores), = rank_exact(np.array([[1.0, 0]], np.float32), docs, ids, top_n=3)
    assert ranked == ["a", "b", "c"] and scores == [1.0, 1.0, 1.0]


def test_rank_exact_matches_full_sort():
    rng = np.random.default_rng(1)
    d = rng.standard_normal((300, 8)).astype(np.float32)
    q = rng.standard_normal((5, 8)).astype(np.float32)
    ids = [f"x{i:03d}" for i in range(300)]
    got = rank_exact(q, d, ids, top_n=20, block=2)
    for qi, (r, _) in enumerate(got):
        exp = [ids[i] for i in np.argsort(-(d @ q[qi]), kind="stable")[:20]]
        assert r == exp
