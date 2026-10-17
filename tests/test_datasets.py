import pytest

from arena import config, datasets


def test_chunk_document_windows():
    cs = datasets.chunk_document("D", " ".join(f"w{i}" for i in range(600)), 250)
    assert [c["id"] for c in cs] == ["D#0", "D#1", "D#2"]
    assert len(cs[2]["text"].split()) == 100


def test_repliqa_gold_and_filters():
    doc = " ".join(["filler"] * 250) + " the lighthouse keeper Mara painted the door blue " + " ".join(["pad"] * 240)
    rows = [
        {"document_id": "D1", "document_extracted": doc, "question_id": "q1", "question": "Who painted the door?",
         "answer": "Mara, the lighthouse keeper.", "long_answer": "the lighthouse keeper Mara painted the door blue",
         "document_topic": "x"},
        {"document_id": "D1", "document_extracted": doc, "question_id": "q2", "question": "unanswerable?",
         "answer": datasets.UNANSWERABLE, "long_answer": "NA", "document_topic": "x"},
    ]
    ds = datasets.build_repliqa(rows)
    assert len(ds.chunks) == 2  # 250 + 8 + 240 words
    assert [q["qid"] for q in ds.queries] == ["q1"]
    assert ds.queries[0]["gold"] == ["D1#1"]


def test_mirage_dedup_and_gold():
    rows = [
        {"query_id": 1, "query": "q?", "answer": ["A"], "source": "nq",
         "doc_pool": {"doc_chunk": ["t1", "t2"], "support": [0, 1]}},
        {"query_id": 2, "query": "q2?", "answer": ["B"], "source": "popqa",
         "doc_pool": {"doc_chunk": ["t2", "t3"], "support": [1, 0]}},
    ]
    ds = datasets.build_mirage(rows)
    assert [c["text"] for c in ds.chunks] == ["t1", "t2", "t3"]
    assert ds.queries[0]["gold"] == ds.queries[1]["gold"] == ["m1"]


def test_sample_is_seeded_and_stable():
    qs = [{"qid": f"q{i}"} for i in range(100)]
    a = datasets.sample_queries(qs, 10)
    assert a == datasets.sample_queries(list(reversed(qs)), 10)
    assert len(a) == 10


def test_repliqa_gold_fallback_is_a_single_window_on_ties():
    # one long-answer token per window, a third nowhere: neither reaches 50 %, both tie for best
    doc = " ".join(["x"] * 249) + " alpha beta " + " ".join(["y"] * 249)
    rows = [{"document_id": "D", "document_extracted": doc, "question_id": "q", "question": "?",
             "answer": "a", "long_answer": "alpha beta gamma", "document_topic": None}]
    q = datasets.build_repliqa(rows).queries[0]
    assert q["gold"] == ["D#0"]


def test_gold_by_coverage_keeps_every_window_above_threshold():
    cands = [{"id": "a", "text": "one two"}, {"id": "b", "text": "one two three"}, {"id": "c", "text": "zzz"}]
    gold, best = datasets.gold_by_coverage("one two three", cands)
    assert gold == ["a", "b"] and best == 1.0


def test_gold_by_coverage_below_threshold_takes_first_best_window():
    cands = [{"id": "a", "text": "one"}, {"id": "b", "text": "two"}, {"id": "c", "text": "zzz"}]
    gold, best = datasets.gold_by_coverage("one two three", cands)
    assert gold == ["a"] and best == pytest.approx(1 / 3)


def test_repliqa_answers_that_say_the_document_does_not_say_are_unanswerable():
    doc = "the keeper Mara painted the door blue"
    rows = [{"document_id": "D", "document_extracted": doc, "question_id": "q", "question": "Who is Dr. Kim?",
             "answer": "The document does not mention anyone named Dr. Kim.", "long_answer": "the keeper Mara",
             "document_topic": "x"}]
    assert datasets.build_repliqa(rows).queries == []


@pytest.mark.parametrize("name", ["repliqa", "mirage"])
def test_load_hf_reads_the_pinned_revision(monkeypatch, name):
    calls = []
    monkeypatch.setattr("datasets.load_dataset", lambda *a, **kw: calls.append((a, kw)) or [])
    datasets.load_hf(name)
    src = config.DATASETS[name]
    assert calls == [((src.hf_id,), {"split": src.split, "revision": src.revision})]
    assert len(src.revision) == 40
