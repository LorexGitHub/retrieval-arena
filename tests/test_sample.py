"""The 1,400-query sample: the first 700 stay, 700 are drawn on their own (spec amendments §7.1)."""
import hashlib

from arena import datasets

from .conftest import make_dataset


def pool(n_docs=30, per_doc=2):
    return [{"qid": f"d{d:02d}-q{i}", "query": f"question {i} on doc {d}?", "answers": [f"a{d}{i}"],
             "gold": [f"d{d:02d}#0"], "document_id": f"d{d:02d}"}
            for d in range(n_docs) for i in range(per_doc)]


FIRST = ["d03-q1", "d05-q0", "d05-q1", "d11-q0", "d17-q1", "d20-q0", "d24-q1", "d29-q0"]


def test_first_sample_stays_unchanged_and_the_sample_reaches_n():
    qs = pool()
    sample = datasets.extend_sample(qs, FIRST, n=20, n_exploration=3)
    assert len(sample) == 20 and len({q["qid"] for q in sample}) == 20
    by_qid = {q["qid"]: q for q in sample}
    for q in qs:
        if q["qid"] in FIRST:
            kept = {k: v for k, v in by_qid[q["qid"]].items() if k != "exploration"}
            assert kept == q


def test_the_first_queries_of_the_first_sample_by_qid_carry_the_flag():
    sample = datasets.extend_sample(pool(), list(reversed(FIRST)), n=20, n_exploration=3)
    assert [q["qid"] for q in sample if q["exploration"]] == ["d03-q1", "d05-q0", "d05-q1"]
    assert all(q["exploration"] is False for q in sample if q["qid"] not in {"d03-q1", "d05-q0", "d05-q1"})


def test_new_queries_never_share_a_document_with_an_exploration_query():
    sample = datasets.extend_sample(pool(), FIRST, n=60, n_exploration=3)  # asks for the whole pool
    new = [q for q in sample if q["qid"] not in FIRST]
    assert new and all(q["document_id"] not in {"d03", "d05"} for q in new)


def test_a_first_sample_query_that_is_no_longer_answerable_is_replaced():
    qs = [q for q in pool() if q["qid"] != "d05-q0"]
    sample = datasets.extend_sample(qs, FIRST, n=20, n_exploration=3)
    assert len(sample) == 20 and "d05-q0" not in {q["qid"] for q in sample}
    assert [q["qid"] for q in sample if q["exploration"]] == ["d03-q1", "d05-q1", "d11-q0"]


def test_a_dataset_without_documents_draws_from_every_other_query():
    qs = [{k: v for k, v in q.items() if k != "document_id"} for q in pool()]
    assert len(datasets.extend_sample(qs, FIRST, n=60, n_exploration=3)) == 60


def test_the_stored_first_sample_is_the_sample_of_the_trial_run():
    def sha16(qids):
        return hashlib.sha256("\n".join(qids).encode()).hexdigest()[:16]

    first = sorted(datasets.first_sample("repliqa"))
    assert len(first) == 700
    assert sha16(first) == "490b28641bfdbecf"        # qids of data/trial-run/repliqa/queries.jsonl
    assert sha16(first[:150]) == "90a58881a83fc126"  # the 150 queries the trial run analysed
    assert len(set(datasets.first_sample("mirage"))) == 700


def test_drawing_again_gives_the_same_sample():
    a = datasets.extend_sample(pool(), FIRST, n=20, n_exploration=3)
    assert a == datasets.extend_sample(list(reversed(pool())), list(reversed(FIRST)), n=20, n_exploration=3)


def test_load_selects_the_exploration_or_the_confirmation_set(tmp_data):
    first = [f"q{i:03d}" for i in range(0, 40, 2)]
    datasets.save(make_dataset(40), first, n=30)  # 20 first queries, all within the 150 flagged
    exploration = datasets.load("repliqa", "exploration").queries
    confirmation = datasets.load("repliqa", "confirmation").queries
    assert [q["qid"] for q in exploration] == first
    assert len(confirmation) == 10 and not {q["qid"] for q in confirmation} & set(first)
    assert len(datasets.load("repliqa").queries) == 30


def test_1000_queries_keep_a_subset_of_the_1400_the_test_run_answered():
    """Spec amendments §7.1 (2026-11-06): the cut keeps the generations already made. It holds because
    both draws of 300 and 700 from more than 4,117 queries take the same branch of random.sample,
    as both datasets' remaining pools do (RepLiQA about 13,500, MIRAGE 6,860)."""
    qs = pool(n_docs=3500)
    first = sorted(q["qid"] for q in qs)[::10][:700]
    small = {q["qid"] for q in datasets.extend_sample(qs, first, n=1000, n_exploration=150)}
    large = {q["qid"] for q in datasets.extend_sample(qs, first, n=1400, n_exploration=150)}
    assert len(small) == 1000 and small < large
