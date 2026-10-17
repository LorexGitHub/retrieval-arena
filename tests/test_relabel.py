"""Gold chunks by answer containment (review board pre-run step 8, issue 05)."""
import pytest

from arena import config, datasets, generate, relabel
from arena.llm import FakeLLM

from .conftest import make_dataset

CHUNKS = {"D#0": "the keeper Mara painted the door blue",
          "D#1": "Mara walked along the shore at dawn",
          "D#2": "a storm broke the lighthouse lamp"}


def query(gold, answer="Mara painted the door blue."):
    return {"qid": "q1", "answers": [answer], "gold": gold}


def test_gold_keeps_the_coverage_windows_that_contain_the_answer():
    # content words of the answer: mara, painted, door, blue; D#1 holds 1 of 4
    [q] = relabel.relabel([query(["D#0", "D#1"])], CHUNKS)
    assert q["gold"] == ["D#0"] and q["gold_coverage_ids"] == ["D#0", "D#1"]


def test_without_a_containing_window_the_best_one_stays():
    [q] = relabel.relabel([query(["D#2", "D#1"])], CHUNKS)  # D#2 holds none of the answer, D#1 holds "mara"
    assert q["gold"] == ["D#1"]


def test_the_sensitivity_gold_uses_theta_0_6():
    chunks = {**CHUNKS, "D#3": "at noon Mara painted the gate red"}
    # answer content words mara, painted, gate, red: D#0 holds 2 of 4 (0.5), D#3 all 4
    [q] = relabel.relabel([query(["D#0", "D#3"], answer="Mara painted the gate red")], chunks)
    assert q["gold"] == ["D#0", "D#3"] and q["gold_t06"] == ["D#3"]


def test_the_stage_rewrites_the_sample_reports_gold_counts_and_is_idempotent(tmp_data):
    chunks = [{"id": cid, "text": t} for cid, t in CHUNKS.items()]
    qs = [{**query(["D#0", "D#1"]), "qid": "q1"}, {**query(["D#0", "D#1"], answer="Mara"), "qid": "q2"}]
    datasets.save(datasets.Dataset("repliqa", chunks, qs), ["q1", "q2"], n=2)
    report = relabel.run("repliqa")
    path = config.dataset_dir("repliqa") / "queries.jsonl"
    first = path.read_bytes()
    assert [q["gold"] for q in datasets.load("repliqa").queries] == [["D#0"], ["D#0", "D#1"]]
    assert report == {"queries": 2, "mean_gold": 1.5, "multi_gold": 1, "mean_gold_coverage": 2.0, "mean_gold_t06": 1.5}
    assert relabel.run("repliqa") == report and path.read_bytes() == first


def test_generation_refuses_a_sample_that_was_not_relabelled(tmp_data):
    datasets.save(make_dataset(4), ["q000", "q001"], n=4)
    with pytest.raises(RuntimeError, match="relabel"):
        generate.run(datasets.load("repliqa"), FakeLLM(lambda s, u: "x"), log=lambda *a: None)
