from arena import config, hybrid
from arena.datasets import Dataset


def test_rrf_rewards_agreement_and_breaks_ties_by_id():
    assert hybrid.rrf([["a", "b", "c"], ["c", "b", "a"]]) == ["a", "c", "b"]  # 1/61 + 1/63 > 2/62
    assert hybrid.rrf([["x"], ["y"]]) == ["x", "y"]


def test_a_chunk_in_one_list_only_still_counts():
    assert hybrid.rrf([["a", "b"], ["c"]]) == ["a", "c", "b"]


def test_table_fuses_bm25_with_each_embedding_model_only():
    queries = [{"qid": "q1", "gold": ["g"]}, {"qid": "q2", "gold": ["h"]}]
    runs = {
        config.BM25_KEY: {"q1": {"ids": ["g", "x"]}, "q2": {"ids": ["x", "y", "z", "w", "v", "h"]}},
        "bge-small": {"q1": {"ids": ["x", "g"]}, "q2": {"ids": ["h", "x"]}},
        "minilm-l12-512": {"q1": {"ids": ["g"]}, "q2": {"ids": ["h"]}},
    }
    df = hybrid.table(Dataset("repliqa", [], queries), runs)
    assert list(df["model"]) == ["bge-small"]
    row = df.iloc[0]
    assert (row["bm25_hit@1"], row["dense_hit@1"], row["hybrid_hit@1"]) == (0.5, 0.5, 0.5)
    assert row["hybrid_hit@3"] == 1.0 and row["gain@3"] == 0.0
