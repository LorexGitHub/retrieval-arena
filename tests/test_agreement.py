"""Judge validation against several raters (spec amendments §3.4, §1.3)."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from arena import annotate, cli, config
from arena.io import write_jsonl

from .test_label_sample import GENS, QUERIES, write_dataset

JUDGES = ("judge-t", "judge-a", "judge-b")
FLIPS = {"gen-a": (8, 8), "gen-b": (4, 3), "gen-c": (0, 0)}  # val items the panel gets wrong: (true 1, true 0)


def test_rater_agreement_matches_a_worked_example():
    # alpha over all three: test_panel's worked example, 13/27. Per pair, alpha = 1 - (2N - 1) d / (n_0 n_1)
    # with d disagreements and n_c the pooled count of label c: author~anna d 1, n 3/7 -> 4/7;
    # author~ben d 2, n 4/6 -> 1/4; anna~ben d 1, n 5/5 -> 16/25
    wide = pd.DataFrame({"author": [1, 1, 1, 0, 1], "anna": [1, 1, 1, 0, 0], "ben": [1, 1, 0, 0, 0]})
    res = annotate.human_agreement(wide)
    assert res["alpha"] == round(13 / 27, 3)
    assert res["pairwise_alpha"] == {"author~anna": round(4 / 7, 3), "author~ben": round(1 / 4, 3),
                                     "anna~ben": round(16 / 25, 3)}
    assert res["mean_pairwise_alpha"] == round((4 / 7 + 1 / 4 + 16 / 25) / 3, 3)


def test_rater_agreement_keeps_items_a_rater_left_out():
    wide = pd.DataFrame({"author": [1, 1, 0, 0], "anna": [1, 1, 0, np.nan], "ben": [1, np.nan, 0, 0]})
    res = annotate.human_agreement(wide)
    assert res["alpha"] == 1.0 and res["n_items"] == 4


def test_a_single_rater_has_no_agreement_among_raters():
    res = annotate.human_agreement(pd.DataFrame({"author": [1, 0, 1]}))
    assert res["alpha"] is None and res["mean_pairwise_alpha"] is None


COMBINATIONS = list(itertools.product((0, 1), repeat=3))


def test_the_human_majority_of_three_raters_on_every_combination():
    labels = pd.DataFrame([{"item": i, "rater": r, "human_correct": v}
                           for i, combo in enumerate(COMBINATIONS) for r, v in zip(("a", "b", "c"), combo)])
    assert annotate.human_majority(labels).tolist() == [float(sum(c) >= 2) for c in COMBINATIONS]


def test_two_raters_who_disagree_give_no_majority():
    labels = pd.DataFrame({"item": [1, 1, 2, 2], "rater": ["a", "b", "a", "b"], "human_correct": [1, 0, 1, 1]})
    majority = annotate.human_majority(labels)
    assert np.isnan(majority[1]) and majority[2] == 1


@pytest.mark.parametrize("panel, tie_break, revised, expected", [
    (0.70, 0.50, False, "pass"),
    (0.667, None, False, "pass"),
    (0.60, 0.70, False, "judge-t alone"),
    (0.60, 0.60, False, "revise the prompt once on the dev items and validate again"),
    (0.70, 0.50, True, "pass"),
    (0.60, 0.70, True, "stop for a new decision"),  # the second round validates the panel only
])
def test_the_outcome_follows_the_validation_steps(monkeypatch, panel, tie_break, revised, expected):
    monkeypatch.setattr(config, "JUDGES", JUDGES)
    assert annotate.outcome(panel, tie_break, revised) == expected


@pytest.fixture
def validation(tmp_data, monkeypatch):
    """The label sample of three generators, three judges and three raters. The human majority is the
    truth: author and anna label it on every item, ben differs on six val items. judge-t votes the truth;
    judge-a and judge-b outvote it on FLIPS val items per generator."""
    monkeypatch.setattr(config, "GENERATORS", GENS)
    monkeypatch.setattr(config, "JUDGES", JUDGES)
    for name, n in QUERIES.items():
        write_dataset(name, n)
    annotate.make_sample()
    d = config.labels_dir()
    key = pd.read_csv(d / "annotation_key.csv")
    truth, panel = {}, {}
    for (g, s), part in key.groupby(["generator", "set"]):
        for rank, item in enumerate(sorted(part.item)):
            truth[item] = panel[item] = rank % 2
        if s == "val":
            ones, zeros = FLIPS[g]
            for item in [i for i in sorted(part.item) if truth[i]][:ones] + [i for i in sorted(part.item) if not truth[i]][:zeros]:
                panel[item] = 1 - truth[item]
    for name, part in key.groupby("dataset"):
        write_jsonl(config.dataset_dir(name) / "judgments.jsonl", [
            {"qid": r.query_id, "condition": r.condition, "generator": r.generator, "judge": j, "status": "ok",
             "correct": truth[r.item] if j == "judge-t" else panel[r.item], "prompt_hash": "h"}
            for r in part.itertuples() for j in JUDGES])
    sheet = pd.read_csv(d / "annotation.csv")
    sheet["human_correct"] = sheet.item.map(truth)
    sheet.to_csv(d / "annotation.csv", index=False)
    annotate.make_rater("anna")
    annotate.make_rater("ben")
    anna, ben = pd.read_csv(d / "annotation_anna.csv"), pd.read_csv(d / "annotation_ben.csv")
    anna["human_correct"] = anna.item.map(truth)
    ben["human_correct"] = ben.item.map(truth)
    odd = ben.set.eq("val") & ben.index.isin(ben[ben.set == "val"].index[:6])
    ben.loc[odd, "human_correct"] = 1 - ben.loc[odd, "human_correct"]
    anna.to_csv(d / "annotation_anna.csv", index=False)
    ben.to_csv(d / "annotation_ben.csv", index=False)
    return truth


def test_the_report_compares_the_panel_with_the_human_majority(validation):
    res = annotate.agreement(n_boot=500)
    val = res["val"]
    assert res["raters"] == ["anna", "author", "ben"]
    assert val["n"] == 120
    # 23 of 120 items wrong; pooled over panel and humans 119 ones and 121 zeros:
    # alpha = 1 - 239 * 23 / (119 * 121)
    assert val["alpha"] == round(1 - 239 * 23 / (119 * 121), 3)
    assert val["alpha_by_judge"]["judge-t"]["alpha"] == 1.0
    assert val["alpha_author_alone"] == {k: val[k] for k in ("n", "alpha", "alpha_95ci")}
    assert val["panel_with_each_rater"]["by_rater"]["anna"]["alpha"] == val["alpha"]
    assert val["human_agreement"]["raters"] == 3
    assert val["human_agreement"]["pairwise_alpha"]["anna~author"] == 1.0
    assert val["human_agreement"]["alpha"] < 1
    assert set(val["by_dataset"]) == {"repliqa", "mirage"}
    assert val["confusion_by_generator"]["gen-a"] == {0: {0: 12, 1: 8}, 1: {0: 8, 1: 12}}


def test_a_caveat_needs_the_whole_ci_below_the_floor(validation):
    by_generator = annotate.agreement(n_boot=500)["val"]["by_generator"]
    a, b, c = (by_generator[g] for g in GENS)
    assert a["alpha"] < 0.3 and a["alpha_95ci"][1] < annotate.ALPHA_FLOOR and a["caveat"]
    assert a["alpha"] == round(1 - 79 * 16 / 1600, 3)  # 16 of 40 wrong, 40 ones and 40 zeros pooled
    assert b["alpha"] < annotate.ALPHA_FLOOR <= b["alpha_95ci"][1] and not b["caveat"]
    assert c["alpha"] == 1.0 and not c["caveat"]


def test_no_context_gets_its_own_caveat(validation):
    """First-HPC-run problem 1, step 3: a panel wrong on every No-Context answer flags No-Context,
    while the retriever trials, judged as before, carry no caveat."""
    d = config.labels_dir()
    key = pd.read_csv(d / "annotation_key.csv")
    for name, part in key.groupby("dataset"):
        write_jsonl(config.dataset_dir(name) / "judgments.jsonl", [
            {"qid": r.query_id, "condition": r.condition, "generator": r.generator, "judge": j, "status": "ok",
             "correct": 1 - validation[r.item] if r.condition == "no_context" else validation[r.item],
             "prompt_hash": "h"}
            for r in part.itertuples() for j in JUDGES])
    by_kind = annotate.agreement(n_boot=500)["val"]["by_kind"]
    assert set(by_kind) == {"no_context", "oracle", "retriever"}
    assert by_kind["no_context"]["n"] == ((key.set == "val") & (key.condition == "no_context")).sum()
    assert by_kind["no_context"]["caveat"] and not by_kind["retriever"]["caveat"]


def test_the_report_states_the_outcome(validation):
    """The panel misses 0.667, the tie-break judge named in advance reaches it; after the one prompt
    revision a panel that misses again stops the run."""
    cli.main(["agreement"])
    written = json.loads((config.labels_dir() / "judge_validation.json").read_text())
    assert written["outcome"] == "judge-t alone"
    assert annotate.agreement(n_boot=20, revised=True)["outcome"] == "stop for a new decision"


def test_no_rater_may_take_the_authors_name(validation):
    with pytest.raises(ValueError, match="author"):
        annotate.make_rater("author")


def test_retest_re_asks_the_tie_break_judge_on_each_datasets_part_of_the_label_key(validation, monkeypatch):
    """Report B5: annotate --make writes one key for both datasets to labels/, not to <dataset>/."""
    from arena.io import read_jsonl
    from arena.llm import FakeLLM
    monkeypatch.setattr(cli, "_llm", lambda model: FakeLLM(lambda s, u: json.dumps({"correct": True}), model))
    key = pd.read_csv(config.labels_dir() / "annotation_key.csv")
    for name in QUERIES:
        assert cli.main(["retest", "--dataset", name]) == 0
        rows = list(read_jsonl(config.dataset_dir(name) / "retest.jsonl"))
        assert sorted((r["qid"], r["condition"], r["generator"]) for r in rows) == sorted(
            zip(*(key[key.dataset == name][c] for c in ("query_id", "condition", "generator"))))
        assert {r["judge"] for r in rows} == {"judge-t"}
    assert annotate.agreement(n_boot=20)["test_retest_identical"] is not None
    assert cli.main(["retest", "--dataset", "repliqa"]) == 0  # a rerun resumes
    assert len(list(read_jsonl(config.dataset_dir("repliqa") / "retest.jsonl"))) == (key.dataset == "repliqa").sum()
